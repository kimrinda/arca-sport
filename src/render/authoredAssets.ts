import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";
import { ENV_SUN_DIRECTION } from "./textures.js";
import { decimateShadowProxySteps } from "./progressiveMerge.js";
import {
  registerStartupRenderer,
  staggerTextureUploads,
  startupScheduler,
  type StartupPriority,
  type StartupScheduler
} from "./startupScheduler.js";

// Authored Blender GLB loading and instancing for the desktop asset gate.
// Models are original project assets under public/assets/jp-v1/models. The game
// keeps its procedural fallback until a model resolves, so a missing or
// slow GLB never blanks the car or the circuit.

// Model GLBs share external textures under jp-v1/models/shared. Without the
// three.js cache every GLB decode re-downloads and re-decodes the same
// 2048 WebP into a fresh bitmap, which exhausted capture memory in
// wave 3. Cache shares the decoded image across loaders.
THREE.Cache.enabled = true;
const loader = new GLTFLoader();
// Class change compression: shipped GLBs carry EXT_meshopt_compression
// geometry and shared external textures. The decoder is the three.js
// addon build of meshoptimizer, no extra download beyond the bundle.
loader.setMeshoptDecoder(MeshoptDecoder);
// KTX2 facade pack. Building color and ORM maps ship as ETC1S
// KTX2 (tools/encode_ktx2.mjs) through KHR_texture_basisu:
// a 2048 facade color map drops from 21.3 MiB RGBA residency
// to about 2.8 MiB in BC1 or ETC2 form with mips included,
// and upload skips mip generation because mips ship in the
// file. Normal maps stay WebP, ETC1S banding on tangent
// space data is the one place the codec shows. The loader
// and Basis transcoder load as a split chunk started by
// setAuthoredStartupRenderer, so the menu bundle does not
// parse them; Vite emits the transcoder wasm and wrapper
// from the three package under the GitHub Pages base.
// loadAuthoredModel awaits that chunk before parsing, so a
// building GLB can never race ahead of its texture loader.
// GPUs without a compressed format transcode to RGBA32 and
// keep working at the old residency.
let ktx2SupportDetected = false;
let ktx2Ready: Promise<void> | null = null;

function startKtx2Loader(renderer: THREE.WebGLRenderer): void {
  if (ktx2Ready) return;
  ktx2Ready = import("three/addons/loaders/KTX2Loader.js")
    .then(({ KTX2Loader }) => {
      const ktx2Loader = new KTX2Loader();
      ktx2Loader.setWorkerLimit(2);
      ktx2Loader.detectSupport(renderer);
      loader.setKTX2Loader(ktx2Loader);
      ktx2SupportDetected = true;
      if (typeof document !== "undefined") {
        document.body.dataset.arcaKtx2 = "1";
      }
    })
    .catch(() => {
      // Without the transcoder chunk, building GLBs fail
      // their basisu requirement and authored waves fall
      // back to procedural dressing instead of blanking.
      ktx2Ready = null;
    });
}
// Meshopt decode off the main thread. Without workers the
// decoder runs synchronously inside GLTFLoader parse, so every
// buffer view of a 1.8 MB building GLB decodes in main thread
// slices the scheduler cannot bound. Two blob workers move
// that decode off thread; GLTFLoader already prefers the async
// decode entry point when workers exist. Guarded: a browser
// or CSP that refuses blob workers keeps the synchronous
// decoder instead of failing module init, and small core
// counts keep the main thread path rather than oversubscribe.
let meshoptWorkers = 0;
if (typeof Worker !== "undefined" && typeof Blob !== "undefined" &&
    typeof URL !== "undefined" && typeof navigator !== "undefined" &&
    (navigator.hardwareConcurrency ?? 0) >= 4) {
  try {
    MeshoptDecoder.useWorkers(2);
    meshoptWorkers = 2;
  } catch {
    meshoptWorkers = 0;
  }
}

/** Meshopt worker count actually enabled, for startup proof. */
export function authoredMeshoptWorkers(): number {
  return meshoptWorkers;
}
const cache = new Map<string, Promise<THREE.Group>>();
const windUniform = { value: 0 };
const leafMaterials = new Set<THREE.Material>();
let alphaToCoverageEnabled = true;

/** Alpha to coverage only helps under an MSAA composer target. On Low
 *  (no samples) it thins authored crowns toward invisibility, so world
 *  quality switches it with the composer sample count. */
export function setAuthoredAlphaToCoverage(enabled: boolean): void {
  alphaToCoverageEnabled = enabled;
  for (const material of leafMaterials) {
    if (material instanceof THREE.MeshStandardMaterial &&
      material.alphaToCoverage !== enabled) {
      material.alphaToCoverage = enabled;
      material.needsUpdate = true;
    }
  }
}

let authoredAnisotropy = 8;

/** Authored maps used to force anisotropy 8 on every tier, so Low
 *  paid High sampling and Ultra never got its 16. World quality
 *  owns the tier value; this setter applies it to the canonical
 *  shared textures already resident and to every later load.
 *  Coordinator wiring: call beside setAuthoredAlphaToCoverage in
 *  world setQuality with the same desired anisotropy value. */
export function setAuthoredAnisotropy(value: number): void {
  if (!Number.isFinite(value) || value <= 0) return;
  authoredAnisotropy = value;
  for (const texture of canonicalTextures.values()) {
    if (texture.anisotropy !== value) {
      texture.anisotropy = value;
      texture.needsUpdate = true;
    }
  }
}

export interface AuthoredPlacement {
  position: THREE.Vector3;
  rotationY?: number;
  /** Small trunk or crown lean in radians, applied before yaw. */
  leanX?: number;
  leanZ?: number;
  scale?: number | THREE.Vector3;
  color?: THREE.Color;
}

export function authoredAssetUrl(file: string): string {
  const configured = import.meta.env?.BASE_URL ?? "/arca-sport/";
  const base = configured.endsWith("/") ? configured : `${configured}/`;
  return file.startsWith("assets/") ? `${base}${file}` : `${base}assets/jp-v1/models/${file}`;
}

// Canonical shared textures. THREE.Cache shares the decoded image
// across GLB loads, but GLTFLoader still mints a fresh Texture object
// per material, and every Texture object uploads its own GPU copy.
// The building facade pack and the vegetation maps are referenced by
// relative URI from up to twenty GLBs, so without this the same 2048
// WebP lived on the GPU many times over. Materials now point at one
// canonical Texture per image source plus sampling state, which is
// also what lets the cell merge below recognize the same surface
// across templates. Sampling state stays in the key: a color map and
// a data map over one image, or two wraps of one image, never merge.
const canonicalTextures = new Map<string, THREE.Texture>();

function textureSourceKey(texture: THREE.Texture): string {
  const image = texture.image as { src?: string; currentSrc?: string } | undefined;
  // Compressed KTX2 textures carry no image URL, only
  // dimensions. GLTFLoader names them from the glTF image
  // name, which is unique per facade file, so the name is
  // the canonical key there. Falling back to uuid would
  // mint one GPU copy per building GLB and erase the KTX2
  // residency win.
  const source = image?.currentSrc || image?.src ||
    ((texture as THREE.CompressedTexture).isCompressedTexture && texture.name
      ? `ktx2:${texture.name}` : texture.uuid);
  return `${source}|${texture.colorSpace}|${texture.wrapS}|${texture.wrapT}|` +
    `${texture.repeat.x},${texture.repeat.y}|${texture.offset.x},${texture.offset.y}|` +
    `${texture.center.x},${texture.center.y}|${texture.rotation}|` +
    `${texture.flipY ? 1 : 0}|${texture.generateMipmaps ? 1 : 0}|` +
    `${texture.minFilter}|${texture.magFilter}`;
}

function shareMaterialTextures(material: THREE.Material): void {
  if (!(material instanceof THREE.MeshStandardMaterial)) return;
  const slots = [
    "map", "normalMap", "roughnessMap", "metalnessMap", "aoMap", "emissiveMap"
  ] as const;
  for (const slot of slots) {
    const texture = material[slot];
    if (!texture) continue;
    const key = textureSourceKey(texture);
    const canonical = canonicalTextures.get(key);
    if (canonical) material[slot] = canonical;
    else canonicalTextures.set(key, texture);
  }
}

/** Canonical shared textures resident so far, one per image
 *  source plus sampling state. This is the exact set a texture
 *  upload stagger should walk; per material texture objects
 *  would upload the same facade map many times. */
export function authoredCanonicalTextures(): THREE.Texture[] {
  return [...canonicalTextures.values()];
}

let startupRenderer: THREE.WebGLRenderer | null = null;
const uploadedAuthoredTextures = new WeakSet<THREE.Texture>();

/**
 * Queue GPU upload for every canonical authored texture not
 * yet uploaded, a few per frame under the startup scheduler
 * budget. Without this, each 2048 facade and vegetation map
 * uploads and generates mips inside the first frame that
 * samples it, which is the authored final hitch. Safe to call
 * after every wave; already uploaded textures are skipped.
 */
export function queueAuthoredTextureUploads(
  renderer: THREE.WebGLRenderer | null = startupRenderer,
  options: {
    scheduler?: StartupScheduler;
    priority?: StartupPriority;
  } = {}
): Promise<{ queued: number; skipped: number }> {
  if (!renderer) return Promise.resolve({ queued: 0, skipped: 0 });
  return staggerTextureUploads(renderer, authoredCanonicalTextures(), {
    scheduler: options.scheduler,
    priority: options.priority ?? "high",
    label: "authored-texture-upload",
    uploaded: uploadedAuthoredTextures
  });
}

/**
 * Register the renderer once at startup. After that, every
 * authored GLB load queues its new canonical textures for
 * staggered upload automatically, so world and main need no
 * per wave wiring. One coordinator line beside renderer
 * creation; until it is wired, uploads stay on first use as
 * before and nothing changes.
 */
export function setAuthoredStartupRenderer(
  renderer: THREE.WebGLRenderer | null
): void {
  startupRenderer = renderer;
  registerStartupRenderer(renderer);
  if (renderer) startKtx2Loader(renderer);
  if (renderer) void queueAuthoredTextureUploads(renderer);
}

/** True once KTX2 hardware support detection ran against a
 *  renderer, for startup proof. */
export function authoredKtx2Ready(): boolean {
  return ktx2SupportDetected;
}

// Limit parallel GLB loads. Waves start many jobs at once and every
// building GLB references the same facade pack textures; unbounded
// parallel loads all miss the image cache together and decode the
// same 2048 WebP many times over, which starved authored final for
// minutes under software rendering. Four in flight keeps the network
// busy while later loads hit the warm texture cache.
let activeLoads = 0;
const loadWaiters: Array<() => void> = [];
async function acquireLoadSlot(): Promise<void> {
  if (activeLoads < 4) {
    activeLoads++;
    return;
  }
  await new Promise<void>((resolve) => loadWaiters.push(resolve));
  activeLoads++;
}
function releaseLoadSlot(): void {
  activeLoads--;
  loadWaiters.shift()?.();
}

export function loadAuthoredModel(file: string): Promise<THREE.Group> {
  const existing = cache.get(file);
  if (existing) return existing;
  const promise = (async () => {
    if (ktx2Ready) await ktx2Ready;
    await acquireLoadSlot();
    if (typeof document !== "undefined") {
      document.body.dataset.arcaAuthoredLoad = `start:${file}`;
    }
    try {
      const gltf = await loader.loadAsync(authoredAssetUrl(file));
      if (typeof document !== "undefined") {
        document.body.dataset.arcaAuthoredLoad = `done:${file}`;
      }
      return gltf;
    } finally {
      releaseLoadSlot();
    }
  })().then(async (gltf) => {
    const root = gltf.scene;
    root.name = file.replace(/\.glb$/i, "");
    const meshes: THREE.Mesh[] = [];
    root.traverse((node) => {
      if (node instanceof THREE.Mesh) meshes.push(node);
    });
    // Material sharing and grading used to run as one
    // synchronous traverse after parse. It is small per GLB
    // but waves land several GLBs together, so it now checks
    // the shared frame budget every 32 meshes.
    const slice = startupScheduler.createSlice(`authored-enhance:${file}`);
    try {
      for (let i = 0; i < meshes.length; i++) {
        const node = meshes[i];
        node.castShadow = true;
        node.receiveShadow = true;
        const materials = Array.isArray(node.material) ? node.material : [node.material];
        for (const material of materials) {
          shareMaterialTextures(material);
          enhanceMaterial(material, node.geometry, file);
        }
        if ((i & 31) === 31) await slice.checkpoint();
      }
    } finally {
      slice.finish();
    }
    if (startupRenderer) void queueAuthoredTextureUploads(startupRenderer);
    // Prewarm the merged template for instanced templates
    // (vegetation and ground singles) under the scheduler, so
    // the later synchronous instantiate call hits the cache
    // instead of paying the merge inside a cell apply slice.
    // Building templates merge per super cell bin instead, and
    // car templates clone, so prewarming those would retain
    // geometry nothing reads. If a cell apply wins the race,
    // the prewarm task finds the cache filled and no-ops.
    if (/^vegetation-/.test(file)) {
      void startupScheduler.enqueue(
        `authored-merge-prewarm:${file}`, "normal",
        () => mergedTemplateAsync(root)
      ).catch(() => undefined);
    }
    return root;
  });
  cache.set(file, promise);
  // A failed load must not poison the cache for the session: a
  // transient network drop during wave 1 would otherwise make
  // every later wave retry return the same rejection and the
  // asset could never land without a page reload.
  promise.catch(() => {
    if (cache.get(file) === promise) cache.delete(file);
  });
  return promise;
}

export function updateAuthoredWind(elapsed: number): void {
  windUniform.value = elapsed;
}

function isLeafMaterial(name: string): boolean {
  return /leaf|canopy|pine|palm|shrub|fern|grass|flower/i.test(name);
}

function enhanceMaterial(
  material: THREE.Material, geometry?: THREE.BufferGeometry, sourceName = ""
): void {
  if (!(material instanceof THREE.MeshStandardMaterial)) return;
  const name = material.name || "";
  const leaf = isLeafMaterial(name);
  // Integration grade, applied once per cloned material: authored GLBs are
  // proofed in Blender Cycles, so in game they need less IBL, deeper leaf
  // and plaster values, and lifted near black metal so fascia, roller
  // doors and roof trim read as material instead of black slabs.
  const groundLeaf = /^(shrub|grass)$/i.test(name) ||
    (leaf && /shrub|groundcover/i.test(sourceName));
  const impostorLeaf = /impostor|silhouette/i.test(name);
  // Building distance grade: facade materials get more sky bounce
  // than the first integration pass. Stacked with texture AO bake,
  // ORM occlusion and vertex AO, env 0.68 left shade facades reading
  // dark dollhouse at chase distance while isolation proof was
  // bright. The pack and kit now carry less baked darkening, and
  // this term finishes the match to the frame.
  material.envMapIntensity = groundLeaf ? 0.34 : impostorLeaf ? 0.36 : leaf ? 0.48
    : /glass/i.test(name) ? 1.15
    : /metal|steel|roof/i.test(name) ? 0.84
    : /plaster|paint|concrete|stone|brick|terracotta|timber|burlap|curtain|sign/i.test(name) ? 0.82
    : 0.62;
  if (/^(grounddecal|weathering)$/i.test(name)) {
    material.transparent = true;
    material.depthWrite = false;
    material.polygonOffset = true;
    material.polygonOffsetFactor = -2;
    material.polygonOffsetUnits = -2;
  }
  if (geometry?.attributes.color) material.vertexColors = true;
  const color = material.color;
  // Templates are enhanced at load and clones again at instancing; the
  // color grade must apply once or plaster and leaves keep darkening.
  const graded = material.userData.arcaGraded === true;
  material.userData.arcaGraded = true;
  const luminance = 0.2126 * color.r + 0.7152 * color.g + 0.0722 * color.b;
  if (!graded && leaf) {
    // Crowns read small and near black in the gate frames: the old
    // deepening grade stacked on instance tint and backlight. Keep a
    // whisper of olive shift, lift green so leaf mass reads at distance.
    // Shrub and grass cards and impostor silhouettes take the opposite
    // grade: at crown values they read as neon flat mounds and
    // green/black rectangles against the terrain.
    // Double tint audit: leaf map, baked vertex color and instance
    // tint already stack three green multiplies before this grade.
    // The old crown grade added a fourth (green 1.04) and the rim
    // emissive a fifth, which is the saturated flat canopy mass.
    // Crown and impostor now desaturate toward olive gray instead.
    if (groundLeaf) color.multiply(new THREE.Color(0.72, 0.84, 0.62));
    else if (impostorLeaf) color.multiply(new THREE.Color(0.77, 0.85, 0.75));
    else color.multiply(new THREE.Color(0.83, 0.90, 0.80));
    material.roughness = Math.max(material.roughness, 0.94);
  } else if (!graded && /plaster|curtain/i.test(name)) {
    color.multiply(new THREE.Color(1.04, 0.99, 0.90));
    material.roughness = Math.max(material.roughness, 0.86);
  } else if (!graded && /paint|sign/i.test(name) && luminance > 0.55) {
    // Guarded like every other grade branch. This branch used to
    // reapply on the gradeOf clone in buildMergedPartsSteps, so
    // Paint trim and shutters baked at 0.88 squared, 0.77, on top
    // of their vertex tint and the photographic paint map. That
    // double darkening was part of the dark dollhouse facade read.
    color.multiplyScalar(0.88);
  } else if (!graded && /concrete|stone/i.test(name)) {
    color.multiply(new THREE.Color(0.95, 0.94, 0.91));
    material.roughness = Math.max(material.roughness, 0.92);
  } else if (!graded && /roof/i.test(name)) {
    color.multiply(new THREE.Color(1.03, 0.99, 0.95));
    material.roughness = Math.max(material.roughness, 0.78);
  } else if (!graded && /bark|timber/i.test(name) &&
      !/siding/i.test(name)) {
    // TimberSiding is a facade surface, not a beam: the beam grade
    // multiplied the photographic siding capture down a second time
    // and was one of the stacked terms behind the dark farmhouses.
    color.multiply(new THREE.Color(0.91, 0.87, 0.81));
    material.roughness = Math.max(material.roughness, 0.95);
  }
  if (!graded && !leaf && luminance >= 0.075 && luminance < 0.17 &&
    /paint|timber|metal|roof|door|sign/i.test(name)) {
    // Shadow side building lift: warehouse and cottage facades facing
    // away from the sun read near black at chase distance. Warm them
    // toward a sky bounce value without washing the sun side.
    color.lerp(new THREE.Color(0.34, 0.33, 0.29), 0.50);
  }
  if (!graded && !leaf && luminance < 0.075 && !/tire|rubber|interior|carbon/i.test(name)) {
    // Black slab and fascia lift: keep it dark, give it a cool sky value.
    color.setRGB(0.13, 0.15, 0.16);
    material.roughness = Math.min(Math.max(material.roughness, 0.48), 0.72);
  }
  if (/lampglow|drl|amberlens|lamplens/i.test(name)) {
    material.emissiveIntensity = Math.min(material.emissiveIntensity || 0.6, 0.85);
  }
  // Mip behaviour is wired through texture sampling (trilinear plus
  // anisotropy in textures.ts). WebGL has no per material mip bias in
  // Three, so no bias is claimed here; cutout edges instead use alpha
  // to coverage under the composer MSAA target, with alphaTest as the
  // fallback on tiers without samples.
  if (material.map) {
    material.map.anisotropy = authoredAnisotropy;
    if (material.map.colorSpace === THREE.NoColorSpace && !/normal|rough|metal|ao/i.test(name)) {
      // GLB color maps arrive sRGB from the loader; leave data maps alone.
    }
  }
  if (leaf) {
    material.side = THREE.DoubleSide;
    // Fuller crowns at chase distance: 0.42 thinned authored leaf cards
    // to sparse dark twigs. Grass and fern keep a slightly higher cut
    // against ground halo; tree leaf goes lower for canopy mass.
    // Tree leaf back to 0.42: at 0.31 the painted card background
    // between leaves passed the test and close hero crowns on the
    // hairpin coast side read as flat green/black rectangles. Crown
    // mass now comes from scale and density, not a lower cut.
    const leafAlphaTest = impostorLeaf ? 0.50 : 0.42;
    if (material.map && material.alphaTest < leafAlphaTest) {
      material.alphaTest = leafAlphaTest;
    }
    material.alphaToCoverage = alphaToCoverageEnabled;
    if (impostorLeaf && material.map) {
      // Far impostor cards are DoubleSide crossed planes: backfaces get a
      // flipped normal and shade near black against the sun, splitting
      // the silhouette into a bright half and a black half. A texture
      // emissive lift stands in for canopy translucency and ambient at
      // backdrop distance, where no card detail resolves anyway.
      // Matched to the crown grade below: impostor brightness and
      // coverage track LOD0 so the swap does not pop lighter or
      // denser. 0.30 flat emissive read as a pale solid card.
      material.emissive.setRGB(0.085, 0.095, 0.080);
      material.emissiveMap = material.map;
    }
    leafMaterials.add(material);
    material.transparent = false;
    material.depthWrite = true;
    // Vegetation wind, canopy variation and translucency.
    // Authored convention from vegetation_kit.py: uv v runs base 0
    // to tip 1 on every leaf spray card, grass blade and palm or
    // fern leaflet strip, so uv.y is the per card wind weight
    // (tips move, bases stay pinned) on top of the height sway.
    // Impostor cards keep height sway only, since their uv spans a
    // whole silhouette.
    //
    // Canopy grade, crown and impostor only, ground leaf and grass
    // placements untouched: per cluster hue and value variation
    // from world position cells, desaturation against the stacked
    // green multiplies, twig read where the painted stem wins over
    // leaf green, alpha erosion for sky holes inside the card,
    // crown depth shade from height above the instance origin, and
    // sun direction backlight translucency replacing the old view
    // rim emissive that haloed every crown edge saturated green.
    const groundWind = groundLeaf || /grass|fern|flower/i.test(name);
    const canopyGrade = !groundWind;
    const strength = groundWind ? 0.065 : /palm/i.test(name) ? 0.055 : 0.034;
    const flutter = groundWind ? 0.045 : /palm/i.test(name) ? 0.032 : 0.018;
    const topHeight = groundWind ? 1.2 : 9;
    material.defines = { ...material.defines, USE_UV: "" };
    material.onBeforeCompile = (shader) => {
      shader.uniforms.uAuthoredWindTime = windUniform;
      shader.uniforms.uAuthoredSunDir = {
        value: new THREE.Vector3(...ENV_SUN_DIRECTION).normalize()
      };
      shader.vertexShader = `uniform float uAuthoredWindTime;
      varying vec3 vAuthoredWorld;
      varying float vAuthoredCrownH;
      #ifdef USE_AUTHORED_ORIGIN
        attribute float aAuthoredOriginY;
      #endif
      ${shader.vertexShader.replace(
        "#include <begin_vertex>",
        `#include <begin_vertex>
        #ifdef USE_INSTANCING
          vec4 authoredWorld = instanceMatrix * vec4(transformed, 1.0);
          float authoredOriginY = instanceMatrix[3].y;
          float authoredLocalY = position.y;
        #elif defined(USE_AUTHORED_ORIGIN)
          // Static super cell merge: placements are baked into world
          // space, so the per placement ground height rides in an
          // attribute and crown height plus wind weight stay relative
          // to each plant instead of saturating on terrain height.
          vec4 authoredWorld = vec4(transformed, 1.0);
          float authoredOriginY = aAuthoredOriginY;
          float authoredLocalY = position.y - aAuthoredOriginY;
        #else
          vec4 authoredWorld = vec4(transformed, 1.0);
          float authoredOriginY = 0.0;
          float authoredLocalY = position.y;
        #endif
        vAuthoredWorld = (modelMatrix * authoredWorld).xyz;
        vAuthoredCrownH = clamp((authoredWorld.y - authoredOriginY)
          / ${topHeight.toFixed(2)}, 0.0, 1.0);
        float authoredHeight = clamp(authoredLocalY / ${topHeight.toFixed(2)}, 0.0, 1.0);
        float authoredTip = ${impostorLeaf ? "1.0" : "0.30 + 0.70 * clamp(vUv.y, 0.0, 1.0)"};
        float authoredWeight = authoredHeight * authoredHeight * authoredTip;
        float authoredPhase = authoredWorld.x * 0.11 + authoredWorld.z * 0.13;
        float authoredGust = sin(uAuthoredWindTime * 1.35 + authoredPhase)
          + 0.45 * sin(uAuthoredWindTime * 2.7 + authoredPhase * 1.7);
        float authoredFlutter = sin(uAuthoredWindTime * 3.1 + authoredPhase * 3.0
          + ${impostorLeaf ? "0.0" : "vUv.y * 4.0"}) * ${flutter.toFixed(3)}
          * authoredHeight * ${impostorLeaf ? "0.0" : "clamp(vUv.y, 0.0, 1.0)"};
        transformed.x += authoredGust * ${strength.toFixed(3)} * authoredWeight
          + authoredFlutter;
        transformed.z += authoredGust * ${(strength * 0.55).toFixed(3)} * authoredWeight
          + authoredFlutter * 0.6;`
      )}`;
      if (canopyGrade) {
        shader.fragmentShader = `uniform vec3 uAuthoredSunDir;
        varying vec3 vAuthoredWorld;
        varying float vAuthoredCrownH;
        float authoredHash(vec3 p) {
          vec3 p3 = fract(p * 0.1031);
          p3 += dot(p3, p3.yzx + 33.33);
          return fract((p3.x + p3.y) * p3.z);
        }
        ${shader.fragmentShader
          .replace(
            "#include <color_fragment>",
            `#include <color_fragment>
            {
              // Cluster cells about 2.6 m: neighbouring spray
              // clusters take different olive, deep green and
              // yellow green registers and values, so the crown
              // stops reading as one flat mass at frame scale.
              vec3 authoredCell = floor(vAuthoredWorld / 2.6);
              float authoredCluster = authoredHash(authoredCell);
              float authoredCluster2 = authoredHash(authoredCell + 17.0);
              float authoredLum = dot(diffuseColor.rgb,
                vec3(0.2126, 0.7152, 0.0722));
              diffuseColor.rgb = mix(diffuseColor.rgb,
                vec3(authoredLum), ${impostorLeaf ? "0.26" : "0.34"});
              vec3 authoredHue = mix(vec3(0.92, 1.00, 0.92),
                vec3(1.04, 1.00, 0.82), authoredCluster);
              authoredHue = mix(authoredHue, vec3(0.80, 0.94, 0.98),
                smoothstep(0.72, 0.95, authoredCluster2) * 0.55);
              diffuseColor.rgb *= authoredHue
                * (0.76 + authoredCluster2 * 0.30);
              // Twig and branchlet read: where red nearly matches
              // green the painted stem is showing, darken it
              // toward bark brown instead of leaf green.
              float authoredTwig = smoothstep(0.86, 1.02,
                diffuseColor.r / max(diffuseColor.g, 0.001));
              diffuseColor.rgb = mix(diffuseColor.rgb,
                diffuseColor.rgb * vec3(0.62, 0.48, 0.36),
                authoredTwig * ${impostorLeaf ? "0.35" : "0.62"});
              // Crown depth: lower and inner crown sits darker
              // and cooler, outer top catches the sky.
              diffuseColor.rgb *= mix(vec3(0.66, 0.74, 0.72),
                vec3(1.06, 1.04, 0.98), vAuthoredCrownH);
              // Sky holes: alpha erosion in patch cells cuts
              // openings inside the card silhouette. Impostor
              // erosion is milder so far coverage matches LOD0.
              float authoredHole = authoredHash(
                floor(vAuthoredWorld / 1.35) + 41.0);
              diffuseColor.a *= ${impostorLeaf
                ? "0.90 + authoredHole * 0.18"
                : "0.78 + authoredHole * 0.40"};
            }`
          )
          .replace(
            "#include <emissivemap_fragment>",
            `#include <emissivemap_fragment>
            {
              // Backlight translucency: leaves glow warm only
              // when looking toward the sun through the crown,
              // scaled by crown height so the shade side and the
              // trunk line stay dark. Small rim keeps the edge
              // from going black against sky.
              vec3 authoredView = normalize(cameraPosition
                - vAuthoredWorld);
              float authoredBack = pow(clamp(
                dot(-authoredView, uAuthoredSunDir), 0.0, 1.0), 3.0);
              float authoredRim = pow(1.0 - abs(dot(
                normalize(vViewPosition), normal)), 2.0);
              totalEmissiveRadiance += diffuseColor.rgb
                * (authoredBack * ${impostorLeaf ? "0.12" : "0.30"}
                  * (0.35 + vAuthoredCrownH * 0.65)
                  + authoredRim * 0.07);
            }`
          )}`;
      }
    };
    // The shader text depends only on the wind and grade
    // parameters below, never on the species name. Keying by
    // name minted a separate program for every leaf material
    // (21 names across the GLB kit) and paid that compile and
    // program switch cost at startup and in every frame. Three
    // still keys map, alpha test, vertex color, instancing and
    // the rest of the material state itself.
    material.customProgramCacheKey = () =>
      `authored-canopy-v4-${strength}-${flutter}-${topHeight}-${impostorLeaf}-${canopyGrade}` +
      `${material.defines?.USE_AUTHORED_ORIGIN !== undefined ? "-origin" : ""}`;
  }
  if (/glass/i.test(name)) {
    // Distance window read. The authored glass is a dark blue grey
    // at 0.48 alpha over a curtain or dark backing, so at chase
    // distance windows collapsed into the facade value and the
    // houses read as blank dollhouse walls. Lift the diffuse
    // toward a sky reflection register and raise alpha so the
    // pane holds a pale blue value against plaster and siding,
    // while the curtain and warm backing still show through.
    // Guarded: the merged bake reads this color once per prim.
    if (!graded) color.setRGB(0.30, 0.42, 0.50);
    material.transparent = true;
    material.opacity = 0.58;
    material.depthWrite = false;
    material.roughness = Math.min(material.roughness, 0.12);
    material.envMapIntensity = 1.35;
  }
  material.needsUpdate = true;
}

export function cloneAuthoredModel(template: THREE.Group, cloneMaterials = true): THREE.Group {
  const clone = template.clone(true);
  if (cloneMaterials) {
    const materialClones = new Map<THREE.Material, THREE.Material>();
    clone.traverse((node) => {
      if (!(node instanceof THREE.Mesh)) return;
      const cloneOne = (material: THREE.Material): THREE.Material => {
        const existing = materialClones.get(material);
        if (existing) return existing;
        const copied = material.clone();
        materialClones.set(material, copied);
        return copied;
      };
      node.material = Array.isArray(node.material)
        ? node.material.map(cloneOne)
        : cloneOne(node.material);
    });
  }
  return clone;
}

interface SourcePrim {
  geometry: THREE.BufferGeometry;
  /** Index range inside geometry, or null for the whole geometry. */
  range: { start: number; count: number } | null;
  material: THREE.Material;
  matrix: THREE.Matrix4;
  name: string;
  /** Placement tint for static super cell merges, where there is no
   *  instance color to carry it. */
  colorMul?: THREE.Color;
  /** Placement ground height for static leaf wind and crown grade. */
  originY?: number;
  /** Template the prim came from, for per template grade rules. */
  templateName: string;
}

function collectSourcePrims(
  template: THREE.Group,
  placementMatrix?: THREE.Matrix4,
  colorMul?: THREE.Color,
  originY?: number
): SourcePrim[] {
  template.updateMatrixWorld(true);
  const rootInverse = new THREE.Matrix4().copy(template.matrixWorld).invert();
  const prims: SourcePrim[] = [];
  template.traverse((node) => {
    if (!(node instanceof THREE.Mesh)) return;
    const local = new THREE.Matrix4().multiplyMatrices(rootInverse, node.matrixWorld);
    const matrix = placementMatrix
      ? new THREE.Matrix4().multiplyMatrices(placementMatrix, local)
      : local;
    if (Array.isArray(node.material) && node.geometry.groups.length > 0) {
      // One GLB mesh with a material per primitive: the renderer draws
      // every group separately, so a farmhouse cell paid 17 main draws
      // plus 17 shadow draws. Split groups out so they can merge.
      for (const group of node.geometry.groups) {
        const material = node.material[group.materialIndex ?? 0];
        if (!material) continue;
        prims.push({
          geometry: node.geometry,
          range: { start: group.start, count: group.count },
          material,
          matrix,
          name: node.name,
          colorMul,
          originY,
          templateName: template.name
        });
      }
    } else {
      const material = Array.isArray(node.material) ? node.material[0] : node.material;
      if (material) {
        prims.push({
          geometry: node.geometry, range: null, material, matrix,
          name: node.name, colorMul, originY, templateName: template.name
        });
      }
    }
  });
  return prims;
}

interface MergedPart {
  geometry: THREE.BufferGeometry;
  material: THREE.Material;
  name: string;
}

interface MergedTemplate {
  parts: MergedPart[];
  /** All opaque prims merged into one position only geometry. Used as a
   *  layer 1 shadow proxy so a 17 material building casts in 1 draw
   *  instead of 17. Null when the template is too small to bother. */
  shadowProxy: THREE.BufferGeometry | null;
  primCount: number;
}

const mergedCache = new WeakMap<THREE.Group, MergedTemplate>();

/** Merge key: prims sharing a color map merge (Timber plus Sign, Metal
 *  plus RoofMetal, Plaster plus Burlap in the building kits), untextured
 *  opaque prims merge into one vertex colored part (Paint, Terracotta,
 *  Foliage, SignPaint). Transparent, alpha cutout and emissive prims
 *  keep their own material so glass, leaf cards and lamp glow survive. */
// Small textured detail prims that merge into the flat vertex colored
// part at LOD1 and in props clusters, with an average tint standing in
// for their map. At LOD1 range (past 64 m) a curtain, door or sack
// reads as its average color; paying a draw each per building cell
// for map detail nobody can resolve was pure overhead. LOD0 keeps
// every map for the near read.
const DETAIL_FLAT_TINTS: Record<string, [number, number, number]> = {
  // Map average stand-ins, lifted with the building facade grade
  // below so the LOD1 and props flat read matches the LOD0 map
  // read instead of stepping darker at the swap ring.
  Curtain: [0.78, 0.71, 0.59],
  DoorPaint: [0.34, 0.46, 0.48],
  TimberVert: [0.42, 0.32, 0.22],
  Burlap: [0.68, 0.57, 0.42],
  Sign: [0.36, 0.28, 0.20],
  LampGlow: [1.0, 0.78, 0.48],
  Bark: [0.34, 0.26, 0.19],
  // Distance bark: at LOD1 and ground single range the trunk read is
  // silhouette, value and shadow, not bark grain. Flat bark folds
  // into the same bucket as the untextured needle, frond and grass
  // prims, which drops pine, palm, shrub and coffee shrub templates
  // from 3 parts to 2. Hero LOD0 keeps the bark map for the near read.
  BarkLod1: [0.36, 0.28, 0.20],
  BarkPineLod1: [0.34, 0.26, 0.19],
  BarkPalmLod1: [0.42, 0.36, 0.27],
  // Facade vine at LOD1 range reads as a green value patch; the
  // photographic leaf map on it was one draw per building cell.
  Foliage: [0.38, 0.47, 0.29]
};

function detailFlatApplies(materialName: string, templateName: string): boolean {
  if (!DETAIL_FLAT_TINTS[materialName]) return false;
  return /lod1|impostor|props/i.test(templateName) ||
    /shrub|groundcover/i.test(templateName);
}

/** Merge identity across templates, not just inside one. The old key
 *  used texture and material uuids, so the same Stone surface from
 *  five building GLBs was five buckets and a farmhouse stayed at 17
 *  parts; the comment claiming 10 was wrong. Identity is now the
 *  authored material name plus canonical map sources, so prims that
 *  share a surface merge across variants and across cells in a super
 *  cell, while distinct facade maps (Stone, Timber, Paint, Metal)
 *  still keep their own photographic read. */
function primMergeKey(material: THREE.Material, templateName = ""): string {
  if (!(material instanceof THREE.MeshStandardMaterial)) {
    return `own:${material.name || material.uuid}`;
  }
  const emissive = material.emissiveIntensity > 0.05 &&
    (material.emissive.r + material.emissive.g + material.emissive.b) > 0.04;
  // LampGlow merges flat at LOD1 (warm tint, no emissive pass) and
  // distance bark merges flat; CurtainWarm keeps its emissive windows.
  if (detailFlatApplies(material.name, templateName)) {
    return `flat:${material.side}`;
  }
  if (material.transparent || material.alphaTest > 0 || emissive) {
    return `own:${material.name}:` +
      `${material.map ? textureSourceKey(material.map) : "-"}:${material.side}:` +
      `${material.transparent ? "blend" : material.alphaTest > 0 ? "mask" : "opaque"}:` +
      `${emissive ? "emis" : "plain"}`;
  }
  if (material.map) {
    return `map:${material.name}:${textureSourceKey(material.map)}:` +
      `${material.normalMap ? textureSourceKey(material.normalMap) : "-"}:` +
      `${material.roughnessMap ? textureSourceKey(material.roughnessMap) : "-"}:` +
      `${material.side}`;
  }
  return `flat:${material.side}`;
}

/** Per placement building grade baked into vertex color at merge.
 *
 *  Root cause of the dark dollhouse and orange roof repeat read:
 *  every building material ships a white baseColorFactor, the
 *  photographic KTX2 map carries the surface, and the authored
 *  vertex tint carries the hue. The material color grades in
 *  enhanceMaterial therefore barely move a facade, while the
 *  vertex tints stack several darkening terms before lighting:
 *  siding walls bake at 0.68 of their tint in the kit, plaster
 *  tints sit at 0.81 to 0.89, warehouse corrugated tints at 0.63
 *  to 0.81, ground AO reaches 0.66 at the plinth, and the world
 *  placement tint is near white. Roof hue comes from two tile
 *  color maps and near identical terracotta tints, so a street of
 *  houses repeats one orange register.
 *
 *  This grade counter lifts each facade class by the amount its
 *  stack lost, mutes roof red toward weathered brown and grey,
 *  and varies roof and facade value per placement from a hash of
 *  the placement position. The hash is stable across LOD0, LOD1
 *  and wave rebuilds because the placement matrix does not move,
 *  so the swap ring keeps the same house colors. Cost is merge
 *  time arithmetic only: no new draws, triangles, materials or
 *  textures, and the KTX2 facade pack is untouched. */
interface BuildingPrimGrade {
  base: [number, number, number];
  /** Roof register for MetalRoof prims, blended in by normal Y so
   *  warehouse corrugated walls lift as facade while the same
   *  prim roof slopes take the roof variation. Null otherwise. */
  roof: [number, number, number] | null;
  contact: boolean;
}

function placementHash(x: number, z: number, salt: number): number {
  let h = Math.imul(Math.round(x * 2), 374761393) ^
    Math.imul(Math.round(z * 2), 668265263) ^
    Math.imul(salt, 2246822519);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

function buildingPrimGrade(prim: SourcePrim): BuildingPrimGrade | null {
  if (!prim.templateName.startsWith("building-")) return null;
  const e = prim.matrix.elements;
  const h1 = placementHash(e[12], e[14], 11);
  const h2 = placementHash(e[12], e[14], 47);
  const facadeValue = 0.97 + h1 * 0.07;
  // Roof register: mute the red channel, lift blue, then spread
  // value and hue per house so neighbours stop matching. Value
  // spans about 0.88 to 1.08 and hue swings browner to greyer.
  const roofValue = 0.88 + h1 * 0.20;
  const roof: [number, number, number] = [
    0.94 * roofValue * (0.96 + h2 * 0.10),
    0.99 * roofValue,
    1.05 * roofValue * (1.06 - h2 * 0.12)
  ];
  switch (prim.material.name) {
    case "RoofTile":
      return { base: roof, roof: null, contact: false };
    case "MetalRoof":
      return {
        base: [1.14 * facadeValue, 1.17 * facadeValue, 1.18 * facadeValue],
        roof: [roof[0] * 1.04, roof[1] * 1.01, roof[2] * 0.98],
        contact: true
      };
    case "Plaster":
      return {
        base: [1.16 * facadeValue, 1.15 * facadeValue, 1.12 * facadeValue],
        roof: null, contact: true
      };
    case "TimberSiding":
      return {
        base: [1.24 * facadeValue, 1.22 * facadeValue, 1.18 * facadeValue],
        roof: null, contact: true
      };
    case "Timber":
      // Beams, posts and fascia share this prim with siding walls,
      // so the lift stays moderate: dark beam tints stay dark,
      // the 0.68 siding stack recovers most of its loss.
      return {
        base: [1.14 * facadeValue, 1.13 * facadeValue, 1.10 * facadeValue],
        roof: null, contact: true
      };
    case "Paint":
      return {
        base: [1.06 * facadeValue, 1.06 * facadeValue, 1.05 * facadeValue],
        roof: null, contact: true
      };
    case "Stone":
      return {
        base: [1.12, 1.11, 1.08], roof: null, contact: true
      };
    case "Concrete":
      return { base: [1.10, 1.10, 1.08], roof: null, contact: true };
    case "Brick":
      return { base: [1.06, 1.09, 1.12], roof: null, contact: true };
    case "DoorPaint":
      return { base: [1.08, 1.08, 1.06], roof: null, contact: true };
    case "Curtain":
      return { base: [1.14, 1.10, 1.02], roof: null, contact: false };
    case "Burlap":
      return { base: [1.08, 1.07, 1.04], roof: null, contact: true };
    case "Metal":
      return { base: [1.10, 1.11, 1.12], roof: null, contact: true };
    case "Foliage":
      return { base: [1.04, 1.09, 1.01], roof: null, contact: true };
    default:
      return null;
  }
}

/** Manual merge of position, normal, uv and color with the graded
 *  material color baked into vertex color. Returns null when a prim
 *  carries attributes this merge does not understand, so the caller can
 *  fall back to the unmerged prim.
 *
 *  Class change startup: preallocated typed arrays and direct
 *  attribute array reads replace JS number array pushes per vertex.
 *  Wave 3 and 4 template merges were the authored final bottleneck
 *  under software rendering; this keeps the exact same output
 *  geometry at memcpy class cost. */
/**
 * Generator form of the merge. Yields every 16384 vertices or
 * indices, counted cumulatively across prims because a super
 * cell is many small prims and a per prim counter would never
 * reach the quantum, so the async driver can check the
 * frame budget inside one building super cell merge, which
 * was the largest single synchronous startup task left: the
 * world yield only ran between cells, never inside one.
 * The synchronous mergePrims below drains the same generator,
 * so output geometry is identical on both paths.
 */
function* mergePrimsSteps(
  prims: SourcePrim[],
  bakeColor: (prim: SourcePrim) => THREE.Color,
  positionOnly = false
): Generator<void, THREE.BufferGeometry | null, void> {
  interface Prepared {
    prim: SourcePrim;
    order: Uint32Array;
    orderCount: number;
    remap: Int32Array;
    start: number;
    count: number;
  }
  const prepared: Prepared[] = [];
  let totalVerts = 0;
  let totalIndices = 0;
  let sinceYield = 0;
  for (const prim of prims) {
    const geo = prim.geometry;
    const pos = geo.attributes.position as THREE.BufferAttribute | undefined;
    if (!pos) return null;
    const index = geo.index;
    const start = prim.range ? prim.range.start : 0;
    const count = prim.range ? prim.range.count : (index ? index.count : pos.count);
    // Vertex remap as a typed array indexed by source vertex,
    // not a Map. A building super cell merge touches hundreds
    // of thousands of indices per wave rebuild, and Map hash
    // lookups per index were the remaining merge cost after the
    // attribute copy went typed. Output geometry is identical.
    const remap = new Int32Array(pos.count).fill(-1);
    const order = new Uint32Array(count);
    let orderCount = 0;
    if (index) {
      const idx = index.array as ArrayLike<number>;
      for (let i = 0; i < count; i++) {
        const sourceIndex = idx[start + i];
        if (remap[sourceIndex] < 0) {
          remap[sourceIndex] = orderCount;
          order[orderCount++] = sourceIndex;
        }
        if ((i & 16383) === 16383) yield;
      }
    } else {
      for (let i = 0; i < count; i++) {
        const sourceIndex = start + i;
        if (remap[sourceIndex] < 0) {
          remap[sourceIndex] = orderCount;
          order[orderCount++] = sourceIndex;
        }
        if ((i & 16383) === 16383) yield;
      }
    }
    prepared.push({ prim, order, orderCount, remap, start, count });
    totalVerts += orderCount;
    totalIndices += count;
    sinceYield += count;
    if (sinceYield >= 16384) {
      sinceYield = 0;
      yield;
    }
  }
  const positions = new Float32Array(totalVerts * 3);
  const normals = positionOnly ? null : new Float32Array(totalVerts * 3);
  const uvs = positionOnly ? null : new Float32Array(totalVerts * 2);
  const colors = positionOnly ? null : new Float32Array(totalVerts * 3);
  const origins = !positionOnly && prims.some((prim) => prim.originY !== undefined)
    ? new Float32Array(totalVerts) : null;
  const indices = new Uint32Array(totalIndices);
  const normalMatrix = new THREE.Matrix3();
  let vertexBase = 0;
  let indexBase = 0;
  for (const { prim, order, orderCount, remap, start, count } of prepared) {
    const geo = prim.geometry;
    const pos = geo.attributes.position as THREE.BufferAttribute;
    const nor = geo.attributes.normal as THREE.BufferAttribute | undefined;
    const uv = geo.attributes.uv as THREE.BufferAttribute | undefined;
    const col = geo.attributes.color as THREE.BufferAttribute | undefined;
    const baked = bakeColor(prim);
    const tint = prim.colorMul
      ? baked.clone().multiply(prim.colorMul) : baked;
    const grade = positionOnly ? null : buildingPrimGrade(prim);
    const e = prim.matrix.elements;
    normalMatrix.getNormalMatrix(prim.matrix);
    const ne = normalMatrix.elements;
    const posArr = pos.array as ArrayLike<number>;
    const norArr = nor ? nor.array as ArrayLike<number> : null;
    const uvArr = uv ? uv.array as ArrayLike<number> : null;
    const colArr = col ? col.array as ArrayLike<number> : null;
    const posItem = pos.itemSize;
    const norItem = nor ? nor.itemSize : 3;
    const uvItem = uv ? uv.itemSize : 2;
    const colItem = col ? col.itemSize : 3;
    // Direct array reads must honor accessor normalization the way
    // BufferAttribute.getX does. Meshopt quantized and Blender color
    // attributes arrive as normalized integers; reading raw 0..255
    // vertex color blew authored trees and buildings to white.
    const normScale = (attr: THREE.BufferAttribute | undefined): number => {
      if (!attr?.normalized) return 1;
      const arr = attr.array;
      if (arr instanceof Uint8Array || arr instanceof Uint8ClampedArray) return 1 / 255;
      if (arr instanceof Uint16Array) return 1 / 65535;
      if (arr instanceof Int8Array) return 1 / 127;
      if (arr instanceof Int16Array) return 1 / 32767;
      return 1;
    };
    const posScale = normScale(pos);
    const norScale = normScale(nor);
    const uvScale = normScale(uv);
    const colScale = normScale(col);
    for (let o = 0; o < orderCount; o++) {
      const i = order[o];
      const v = vertexBase + o;
      const px = posArr[i * posItem] * posScale;
      const py = posArr[i * posItem + 1] * posScale;
      const pz = posArr[i * posItem + 2] * posScale;
      positions[v * 3] = e[0] * px + e[4] * py + e[8] * pz + e[12];
      positions[v * 3 + 1] = e[1] * px + e[5] * py + e[9] * pz + e[13];
      positions[v * 3 + 2] = e[2] * px + e[6] * py + e[10] * pz + e[14];
      if (origins) origins[v] = prim.originY ?? 0;
      if (!positionOnly && normals && uvs && colors) {
        if (norArr) {
          const nx = norArr[i * norItem] * norScale;
          const ny = norArr[i * norItem + 1] * norScale;
          const nz = norArr[i * norItem + 2] * norScale;
          let tx = ne[0] * nx + ne[3] * ny + ne[6] * nz;
          let ty = ne[1] * nx + ne[4] * ny + ne[7] * nz;
          let tz = ne[2] * nx + ne[5] * ny + ne[8] * nz;
          const len = Math.sqrt(tx * tx + ty * ty + tz * tz) || 1;
          tx /= len; ty /= len; tz /= len;
          normals[v * 3] = tx;
          normals[v * 3 + 1] = ty;
          normals[v * 3 + 2] = tz;
        } else {
          normals[v * 3] = 0;
          normals[v * 3 + 1] = 1;
          normals[v * 3 + 2] = 0;
        }
        uvs[v * 2] = uvArr ? uvArr[i * uvItem] * uvScale : 0;
        uvs[v * 2 + 1] = uvArr ? uvArr[i * uvItem + 1] * uvScale : 0;
        let gradeR = 1;
        let gradeG = 1;
        let gradeB = 1;
        if (grade) {
          // Contact band: mild extra grounding shade in the first
          // 0.9 m, on top of the authored ground AO and the world
          // grounding discs. Saturates low so LOD1 walls without
          // band splits interpolate to nearly the same values.
          let contact = 1;
          if (grade.contact) {
            const ct = Math.min(1, Math.max(0, (py - 0.05) / 0.85));
            contact = 0.88 + 0.12 * ct * ct * (3 - 2 * ct);
          }
          gradeR = grade.base[0] * contact;
          gradeG = grade.base[1] * contact;
          gradeB = grade.base[2] * contact;
          if (grade.roof) {
            const ny = norArr ? norArr[i * norItem + 1] * norScale : 1;
            const bt = Math.min(1, Math.max(0, (ny - 0.35) / 0.20));
            const blend = bt * bt * (3 - 2 * bt);
            gradeR += (grade.roof[0] - gradeR) * blend;
            gradeG += (grade.roof[1] - gradeG) * blend;
            gradeB += (grade.roof[2] - gradeB) * blend;
          }
        }
        colors[v * 3] = (colArr ? colArr[i * colItem] * colScale : 1) * tint.r * gradeR;
        colors[v * 3 + 1] = (colArr ? colArr[i * colItem + 1] * colScale : 1) * tint.g * gradeG;
        colors[v * 3 + 2] = (colArr ? colArr[i * colItem + 2] * colScale : 1) * tint.b * gradeB;
      }
      if ((o & 16383) === 16383) yield;
    }
    const index = geo.index;
    if (index) {
      const idx = index.array as ArrayLike<number>;
      for (let i = 0; i < count; i++) {
        indices[indexBase + i] = vertexBase + remap[idx[start + i]];
        if ((i & 32767) === 32767) yield;
      }
    } else {
      for (let i = 0; i < count; i++) {
        indices[indexBase + i] = vertexBase + remap[start + i];
        if ((i & 32767) === 32767) yield;
      }
    }
    vertexBase += orderCount;
    indexBase += count;
    sinceYield += orderCount + count;
    if (sinceYield >= 16384) {
      sinceYield = 0;
      yield;
    }
  }
  const merged = new THREE.BufferGeometry();
  merged.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  if (!positionOnly && normals && uvs && colors) {
    merged.setAttribute("normal", new THREE.BufferAttribute(normals, 3));
    merged.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
    merged.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    if (origins) {
      merged.setAttribute("aAuthoredOriginY", new THREE.BufferAttribute(origins, 1));
    }
  }
  merged.setIndex(new THREE.BufferAttribute(indices, 1));
  merged.computeBoundingSphere();
  return merged;
}

function mergePrims(
  prims: SourcePrim[],
  bakeColor: (prim: SourcePrim) => THREE.Color,
  positionOnly = false
): THREE.BufferGeometry | null {
  return drainSteps(mergePrimsSteps(prims, bakeColor, positionOnly));
}

/** Drive generator steps to completion synchronously. */
function drainSteps<T>(steps: Generator<void, T, void>): T {
  let next = steps.next();
  while (!next.done) next = steps.next();
  return next.value;
}

/** Drive generator steps under the shared frame budget. The
 *  slice checkpoint yields to the next frame only when the
 *  budget expired, so small merges stay a single slice and
 *  large ones interleave with rendering and GLB parse. */
async function driveSteps<T>(
  steps: Generator<void, T, void>,
  label: string,
  scheduler: StartupScheduler = startupScheduler
): Promise<T> {
  const slice = scheduler.createSlice(label);
  try {
    let next = steps.next();
    while (!next.done) {
      await slice.checkpoint();
      next = steps.next();
    }
    return next.value;
  } finally {
    slice.finish();
  }
}

/** Bucket prims by shared surface and merge each bucket into one
 *  geometry. Shared by the per template instanced path and the static
 *  super cell path, so both grade and bake color identically. */
function* buildMergedPartsSteps(
  prims: SourcePrim[],
  staticOrigin: boolean
): Generator<void, { parts: MergedPart[]; opaque: SourcePrim[] }, void> {
  // Grade a clone of each distinct material once, then bake its color.
  const graded = new Map<THREE.Material, THREE.Material>();
  const gradeOf = (prim: SourcePrim): THREE.Material => {
    let entry = graded.get(prim.material);
    if (!entry) {
      entry = prim.material.clone();
      enhanceMaterial(entry, prim.geometry, prim.templateName);
      graded.set(prim.material, entry);
    }
    return entry;
  };
  const buckets = new Map<string, SourcePrim[]>();
  for (const prim of prims) {
    const key = primMergeKey(gradeOf(prim), prim.templateName);
    const list = buckets.get(key) ?? [];
    list.push(prim);
    buckets.set(key, list);
  }
  const parts: MergedPart[] = [];
  for (const [key, list] of buckets) {
    // Representative: an untextured leaf material wins a mixed flat
    // bucket (flat bark plus needle, frond or grass prims) so the
    // merged part keeps the wind shader and leaf grade instead of
    // freezing as bark, and no bark map leaks onto needle geometry.
    const representative = list.find((prim) =>
      isLeafMaterial(prim.material.name) &&
      !(prim.material instanceof THREE.MeshStandardMaterial && prim.material.map)) ??
      list.find((prim) => isLeafMaterial(prim.material.name)) ?? list[0];
    const geometry = yield* mergePrimsSteps(list, (prim) => {
      const detailTint = DETAIL_FLAT_TINTS[prim.material.name];
      if (detailTint && key.startsWith("flat:") &&
        prim.material instanceof THREE.MeshStandardMaterial && prim.material.map) {
        return new THREE.Color(detailTint[0], detailTint[1], detailTint[2]);
      }
      const gradedMaterial = gradeOf(prim);
      return gradedMaterial instanceof THREE.MeshStandardMaterial
        ? gradedMaterial.color
        : new THREE.Color(1, 1, 1);
    });
    if (!geometry) continue;
    const material = gradeOf(representative).clone();
    if (material instanceof THREE.MeshStandardMaterial) {
      // Color now lives in vertex color; keep map, roughness, alpha and
      // wind shader from the representative material of the bucket.
      material.color.setRGB(1, 1, 1);
      material.vertexColors = true;
      if (key.startsWith("flat:")) {
        material.roughness = Math.max(material.roughness, 0.86);
        material.metalness = 0;
        // Match the facade sky bounce register. At 0.5 the flat
        // detail bucket (LOD1 curtain, door, burlap, foliage and
        // props detail) stepped visibly darker than the mapped
        // LOD0 surfaces around it at the swap ring.
        material.envMapIntensity = 0.72;
        // Flat means vertex color only. A detail flat representative
        // (Foliage, Burlap, distance bark) must not drag its map onto
        // every other prim that folded into the bucket.
        material.map = null;
        material.normalMap = null;
        material.roughnessMap = null;
        material.metalnessMap = null;
        material.aoMap = null;
        material.alphaTest = 0;
      }
      // Material.clone drops onBeforeCompile, so leaf parts would lose
      // the wind shader. Re-enhance leaf clones; the graded flag in
      // userData survives cloning, so color grading does not reapply
      // on top of the baked vertex color.
      if (isLeafMaterial(material.name)) {
        enhanceMaterial(material, geometry, representative.templateName);
        material.color.setRGB(1, 1, 1);
        material.vertexColors = true;
        if (staticOrigin) {
          material.defines = { ...material.defines, USE_AUTHORED_ORIGIN: "" };
        }
      }
      material.needsUpdate = true;
    }
    const names = [...new Set(list.map((prim) =>
      prim.material.name || prim.name || prim.templateName))];
    parts.push({ geometry, material, name: names.join("+") });
  }
  // Shadow proxy prims: opaque structure only. Facade vine,
  // curtains, lamp glow, ground decals, weathering and flat
  // concrete aprons cast nothing a chase camera can read, and
  // vine cards welded into the proxy would cast a solid patch
  // where the color pass shows leaves. Walls, roof, timber and
  // props carry the silhouette. The proxy geometry itself is
  // grid decimated at build time in both callers below.
  const opaque = prims.filter((prim) => {
    if (/^(foliage|curtain|lampglow|grounddecal|weathering|concrete)$/i
      .test(prim.material.name)) return false;
    const material = gradeOf(prim);
    return !(material instanceof THREE.MeshStandardMaterial) ||
      (!material.transparent && material.alphaTest <= 0);
  });
  return { parts, opaque };
}

function buildMergedParts(
  prims: SourcePrim[],
  staticOrigin: boolean
): { parts: MergedPart[]; opaque: SourcePrim[] } {
  return drainSteps(buildMergedPartsSteps(prims, staticOrigin));
}

/** Merge opaque prims into one position only proxy, then weld
 *  it onto a 20 cm grid. The full detail proxy replayed about
 *  310k triangles into the coffee shadow map, as much as the
 *  buildings themselves; decimation keeps the silhouette at
 *  shadow texel scale for a fraction of that submission. */
function* buildShadowProxySteps(
  prims: SourcePrim[]
): Generator<void, THREE.BufferGeometry | null, void> {
  const merged = yield* mergePrimsSteps(
    prims, () => new THREE.Color(1, 1, 1), true);
  if (!merged) return null;
  const { geometry } = yield* decimateShadowProxySteps(merged, 0.2);
  if (geometry !== merged) merged.dispose();
  return geometry;
}

function buildShadowProxy(prims: SourcePrim[]): THREE.BufferGeometry | null {
  return drainSteps(buildShadowProxySteps(prims));
}

function* mergedTemplateSteps(
  template: THREE.Group
): Generator<void, MergedTemplate, void> {
  const prims = collectSourcePrims(template);
  const { parts, opaque } = yield* buildMergedPartsSteps(prims, false);
  // Shadow proxy only pays when the prim count is high (buildings and
  // props clusters). Trees keep per prim casting so leaf alpha shadows
  // stay cut out instead of solid card silhouettes.
  let shadowProxy: THREE.BufferGeometry | null = null;
  if (prims.length >= 5) {
    shadowProxy = yield* buildShadowProxySteps(opaque);
  }
  return { parts, shadowProxy, primCount: prims.length };
}

function mergedTemplate(template: THREE.Group): MergedTemplate {
  const cached = mergedCache.get(template);
  if (cached) return cached;
  const result = drainSteps(mergedTemplateSteps(template));
  mergedCache.set(template, result);
  return result;
}

const mergedPromiseCache = new WeakMap<THREE.Group, Promise<MergedTemplate>>();

/**
 * Async merged template under the frame budget. Concurrent
 * callers share one promise, and the result lands in the same
 * cache the synchronous path reads, so whichever path runs
 * first pays and the other is a cache hit. This is the
 * prewarm entry point loadAuthoredModel queues for vegetation
 * templates and the coordinator can await before a cell apply.
 */
export function mergedTemplateAsync(
  template: THREE.Group,
  options: { scheduler?: StartupScheduler; label?: string } = {}
): Promise<MergedTemplate> {
  const cached = mergedCache.get(template);
  if (cached) return Promise.resolve(cached);
  const existing = mergedPromiseCache.get(template);
  if (existing) return existing;
  const promise = driveSteps(
    mergedTemplateSteps(template),
    options.label ?? `authored-merge:${template.name}`,
    options.scheduler
  ).then((result) => {
    // A synchronous instantiate may have won the race while
    // this merge was chunking. Keep the resident copy and
    // dispose the duplicate instead of leaking its geometry.
    const resident = mergedCache.get(template);
    if (resident && resident !== result) {
      for (const part of result.parts) part.geometry.dispose();
      result.shadowProxy?.dispose();
      return resident;
    }
    mergedCache.set(template, result);
    return result;
  });
  mergedPromiseCache.set(template, promise);
  promise.catch(() => {
    if (mergedPromiseCache.get(template) === promise) {
      mergedPromiseCache.delete(template);
    }
  });
  return promise;
}

/** Prewarm alias with a name the coordinator wiring can read. */
export function prewarmAuthoredTemplate(
  template: THREE.Group,
  options: { scheduler?: StartupScheduler; label?: string } = {}
): Promise<void> {
  return mergedTemplateAsync(template, options).then(() => undefined);
}

const shadowProxyMaterial = new THREE.MeshBasicMaterial({
  colorWrite: false,
  depthWrite: false
});

// Leaf alpha depth material so crown shadows dapple through the
// card cutout instead of casting the full card rectangle. Cached
// per source material; the shadow map then matches the sky holes
// the canopy grade erodes in the color pass as closely as a
// cutout depth pass can.
const leafDepthMaterials = new Map<string, THREE.MeshDepthMaterial>();
function leafDepthMaterial(
  material: THREE.Material
): THREE.MeshDepthMaterial | null {
  if (!(material instanceof THREE.MeshStandardMaterial)) return null;
  if (!isLeafMaterial(material.name) || !material.map || material.alphaTest <= 0) {
    return null;
  }
  // Keyed by surface, not material object: super cell rebuilds mint
  // fresh material clones per wave and must not grow this cache.
  const key = `${material.name}:${textureSourceKey(material.map)}:${material.alphaTest}`;
  let depth = leafDepthMaterials.get(key);
  if (!depth) {
    depth = new THREE.MeshDepthMaterial({
      depthPacking: THREE.RGBADepthPacking,
      map: material.map,
      alphaTest: material.alphaTest
    });
    leafDepthMaterials.set(key, depth);
  }
  return depth;
}

/**
 * Instance a GLB across placements with draw architecture: prims merge
 * by shared surface into instanced parts per cell. A building
 * template keeps one part per distinct facade map (11 at LOD1, up to
 * 17 at LOD0), which is why buildings use the super cell merge below
 * instead of one instanced cell per variant. Multi material
 * templates cast shadows through one merged layer 1 proxy instead of
 * replaying every material group into the shadow map. The sun shadow
 * camera must enable layer 1 (world.ts does); the main camera never
 * sees the proxy.
 */
export interface InstantiateAuthoredOptions {
  castShadow?: boolean;
  receiveShadow?: boolean;
  name?: string;
  scheduler?: StartupScheduler;
  label?: string;
}

function* instantiateAuthoredModelSteps(
  template: THREE.Group,
  placements: AuthoredPlacement[],
  options: InstantiateAuthoredOptions,
  merged: MergedTemplate
): Generator<void, THREE.Group, void> {
  const group = new THREE.Group();
  group.name = options.name ?? `${template.name}-instances`;
  if (placements.length === 0) return group;
  const castShadow = options.castShadow ?? true;
  const useProxy = castShadow && merged.shadowProxy !== null;
  const quaternion = new THREE.Quaternion();
  const euler = new THREE.Euler();
  const scale = new THREE.Vector3();
  const matrices: THREE.Matrix4[] = [];
  for (let i = 0; i < placements.length; i++) {
    const placement = placements[i];
    euler.set(placement.leanX ?? 0, placement.rotationY ?? 0, placement.leanZ ?? 0, "YXZ");
    quaternion.setFromEuler(euler);
    if (typeof placement.scale === "number") scale.setScalar(placement.scale);
    else if (placement.scale) scale.copy(placement.scale);
    else scale.setScalar(1);
    matrices.push(new THREE.Matrix4().compose(placement.position, quaternion, scale));
    if ((i & 511) === 511) yield;
  }
  function* fillSteps(
    instanced: THREE.InstancedMesh, withColor: boolean
  ): Generator<void, void, void> {
    for (let index = 0; index < matrices.length; index++) {
      instanced.setMatrixAt(index, matrices[index]);
      if (withColor && placements[index].color) {
        instanced.setColorAt(index, placements[index].color as THREE.Color);
      }
      if ((index & 511) === 511) yield;
    }
    instanced.instanceMatrix.needsUpdate = true;
    if (instanced.instanceColor) instanced.instanceColor.needsUpdate = true;
    instanced.computeBoundingSphere();
  }
  // Shadow whitelist for small templates (trees): only the largest part,
  // the canopy, casts. Bark and needle prims replaying into the shadow
  // map cost a draw per cell for a silhouette the canopy already owns.
  let castPart: MergedPart | null = null;
  if (castShadow && !useProxy) {
    for (const part of merged.parts) {
      const count = part.geometry.index?.count ?? 0;
      if (!castPart || count > (castPart.geometry.index?.count ?? 0)) castPart = part;
    }
  }
  for (const part of merged.parts) {
    const instanced = new THREE.InstancedMesh(part.geometry, part.material, placements.length);
    instanced.name = part.name || template.name;
    instanced.castShadow = part === castPart;
    instanced.userData.baseCastShadow = instanced.castShadow;
    if (instanced.castShadow) {
      const depth = leafDepthMaterial(part.material);
      if (depth) instanced.customDepthMaterial = depth;
    }
    instanced.receiveShadow = options.receiveShadow ?? true;
    instanced.frustumCulled = true;
    yield* fillSteps(instanced, true);
    group.add(instanced);
  }
  if (useProxy && merged.shadowProxy) {
    const proxy = new THREE.InstancedMesh(
      merged.shadowProxy, shadowProxyMaterial, placements.length);
    proxy.name = `${template.name}:shadowproxy`;
    proxy.castShadow = true;
    proxy.userData.baseCastShadow = true;
    proxy.receiveShadow = false;
    proxy.frustumCulled = true;
    proxy.layers.set(1);
    yield* fillSteps(proxy, false);
    group.add(proxy);
  }
  group.userData.authoredPrimCount = merged.primCount;
  group.userData.authoredPartCount = merged.parts.length;
  return group;
}

export function instantiateAuthoredModel(
  template: THREE.Group,
  placements: AuthoredPlacement[],
  options: InstantiateAuthoredOptions = {}
): THREE.Group {
  const merged = placements.length === 0
    ? { parts: [], shadowProxy: null, primCount: 0 }
    : mergedTemplate(template);
  return drainSteps(
    instantiateAuthoredModelSteps(template, placements, options, merged));
}

/**
 * Async instancing under the frame budget: template merge,
 * placement matrices and instance fill all check the slice
 * budget, so a dense ground or hero cell no longer lands as
 * one synchronous block inside a wave apply. Output group is
 * identical to the synchronous path. Coordinator wiring is a
 * one line await swap in world instantiateCell.
 */
export async function instantiateAuthoredModelAsync(
  template: THREE.Group,
  placements: AuthoredPlacement[],
  options: InstantiateAuthoredOptions = {}
): Promise<THREE.Group> {
  const merged = placements.length === 0
    ? { parts: [], shadowProxy: null, primCount: 0 }
    : await mergedTemplateAsync(template, {
        scheduler: options.scheduler,
        label: options.label
      });
  return driveSteps(
    instantiateAuthoredModelSteps(template, placements, options, merged),
    options.label ?? `authored-instantiate:${options.name ?? template.name}`,
    options.scheduler
  );
}

export interface AuthoredSuperCellEntry {
  template: THREE.Group;
  placements: AuthoredPlacement[];
}

/**
 * Static cell merge across templates and placements, by shared
 * surface. This is the coffee draw budget architecture: building
 * variants and props clusters in one spatial bin share the facade
 * pack, so Stone, Timber, Paint, Metal, Glass and the rest each draw
 * once for the whole bin instead of once per building cell. A coffee
 * bin holding three farmhouses and a props cluster drops from about
 * 41 main draws plus 4 shadow proxies to about 12 main draws plus 1
 * proxy, with identical triangles, density and placement tint (tint
 * bakes into vertex color, there is no instance color).
 *
 * Tradeoffs the caller owns: geometry is baked per bin, so bins stay
 * small enough for frustum culling and LOD rings to mean something,
 * and a bin rebuilds when a better template lands in a later wave.
 * Shadow casting is a whitelist: with shadowProxy the opaque prims
 * cast through one merged layer 1 proxy and no part casts itself;
 * without it only alpha leaf buckets cast, through the cutout depth
 * material, so crowns never cast solid card silhouettes.
 */
export interface InstantiateSuperCellOptions {
  castShadow?: boolean;
  receiveShadow?: boolean;
  shadowProxy?: boolean;
  name?: string;
  scheduler?: StartupScheduler;
  label?: string;
}

function* instantiateAuthoredSuperCellSteps(
  entries: AuthoredSuperCellEntry[],
  options: InstantiateSuperCellOptions
): Generator<void, THREE.Group, void> {
  const group = new THREE.Group();
  group.name = options.name ?? "authored-super-cell";
  const prims: SourcePrim[] = [];
  const quaternion = new THREE.Quaternion();
  const euler = new THREE.Euler();
  const scale = new THREE.Vector3();
  let collected = 0;
  for (const entry of entries) {
    for (const placement of entry.placements) {
      euler.set(placement.leanX ?? 0, placement.rotationY ?? 0, placement.leanZ ?? 0, "YXZ");
      quaternion.setFromEuler(euler);
      if (typeof placement.scale === "number") scale.setScalar(placement.scale);
      else if (placement.scale) scale.copy(placement.scale);
      else scale.setScalar(1);
      const matrix = new THREE.Matrix4().compose(placement.position, quaternion, scale);
      prims.push(...collectSourcePrims(
        entry.template, matrix, placement.color, placement.position.y));
      collected += 1;
      if ((collected & 63) === 0) yield;
    }
  }
  if (prims.length === 0) return group;
  const { parts, opaque } = yield* buildMergedPartsSteps(prims, true);
  const castShadow = options.castShadow ?? true;
  const useProxy = castShadow && (options.shadowProxy ?? false);
  for (const part of parts) {
    const mesh = new THREE.Mesh(part.geometry, part.material);
    mesh.name = part.name;
    const leafCast = castShadow && !useProxy &&
      part.material instanceof THREE.MeshStandardMaterial &&
      isLeafMaterial(part.material.name) && part.material.alphaTest > 0;
    mesh.castShadow = leafCast;
    mesh.userData.baseCastShadow = leafCast;
    if (leafCast) {
      const depth = leafDepthMaterial(part.material);
      if (depth) mesh.customDepthMaterial = depth;
    }
    mesh.receiveShadow = options.receiveShadow ?? true;
    mesh.frustumCulled = true;
    if (!part.geometry.boundingSphere) part.geometry.computeBoundingSphere();
    group.add(mesh);
  }
  if (useProxy && opaque.length > 0) {
    const proxyGeometry = yield* buildShadowProxySteps(opaque);
    if (proxyGeometry) {
      const proxy = new THREE.Mesh(proxyGeometry, shadowProxyMaterial);
      proxy.name = `${group.name}:shadowproxy`;
      proxy.castShadow = true;
      proxy.userData.baseCastShadow = true;
      proxy.receiveShadow = false;
      proxy.frustumCulled = true;
      if (!proxyGeometry.boundingSphere) proxyGeometry.computeBoundingSphere();
      proxy.layers.set(1);
      group.add(proxy);
    }
  }
  group.userData.authoredPrimCount = prims.length;
  group.userData.authoredPartCount = parts.length;
  return group;
}

export function instantiateAuthoredSuperCell(
  entries: AuthoredSuperCellEntry[],
  options: InstantiateSuperCellOptions = {}
): THREE.Group {
  return drainSteps(instantiateAuthoredSuperCellSteps(entries, options));
}

/**
 * Async super cell merge under the frame budget. This is the
 * big one: a coffee bin merge plus shadow proxy decimation
 * was a single synchronous task per bin per wave rebuild, and
 * the world yield between cells could not bound it. Prim
 * collection, bucket merge and proxy decimation now check
 * the slice budget throughout. Output group is identical to
 * the synchronous path; coordinator wiring is a one line
 * await swap in world instantiateCell.
 */
export function instantiateAuthoredSuperCellAsync(
  entries: AuthoredSuperCellEntry[],
  options: InstantiateSuperCellOptions = {}
): Promise<THREE.Group> {
  return driveSteps(
    instantiateAuthoredSuperCellSteps(entries, options),
    options.label ?? `authored-supercell:${options.name ?? "cell"}`,
    options.scheduler
  );
}

/** Dispose a merged authored group being replaced by a better LOD.
 *  Material dispose never touches textures, so canonical shared
 *  facade and vegetation maps survive the swap. */
export function disposeAuthoredGroup(root: THREE.Object3D): void {
  root.traverse((node) => {
    if (!(node instanceof THREE.Mesh)) return;
    node.geometry.dispose();
    const materials = Array.isArray(node.material) ? node.material : [node.material];
    for (const material of materials) material.dispose();
  });
}

export function authoredModelStats(root: THREE.Object3D): {
  triangles: number;
  draws: number;
  materials: string[];
  nodes: string[];
} {
  let triangles = 0;
  let draws = 0;
  const materials = new Set<string>();
  const nodes: string[] = [];
  root.traverse((node) => {
    if (node.name) nodes.push(node.name);
    if (!(node instanceof THREE.Mesh)) return;
    draws++;
    const count = node.geometry.index
      ? node.geometry.index.count
      : node.geometry.attributes.position?.count ?? 0;
    const instances = node instanceof THREE.InstancedMesh ? node.count : 1;
    triangles += Math.round(count / 3) * instances;
    const entries = Array.isArray(node.material) ? node.material : [node.material];
    for (const material of entries) if (material.name) materials.add(material.name);
  });
  return { triangles, draws, materials: [...materials].sort(), nodes };
}
