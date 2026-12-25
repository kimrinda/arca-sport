import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

// Authored Blender GLB loading and instancing for the desktop asset gate.
// Models are original project assets under public/assets/models. The game
// keeps its procedural fallback until a model resolves, so a missing or
// slow GLB never blanks the car or the circuit.

const loader = new GLTFLoader();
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
  return `${base}assets/models/${file}`;
}

export function loadAuthoredModel(file: string): Promise<THREE.Group> {
  const existing = cache.get(file);
  if (existing) return existing;
  const promise = loader.loadAsync(authoredAssetUrl(file)).then((gltf) => {
    const root = gltf.scene;
    root.name = file.replace(/\.glb$/i, "");
    root.traverse((node) => {
      if (node instanceof THREE.Mesh) {
        node.castShadow = true;
        node.receiveShadow = true;
        const materials = Array.isArray(node.material) ? node.material : [node.material];
        for (const material of materials) enhanceMaterial(material, node.geometry, file);
      }
    });
    return root;
  });
  cache.set(file, promise);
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
  material.envMapIntensity = groundLeaf ? 0.20 : impostorLeaf ? 0.22 : leaf ? 0.30
    : /glass/i.test(name) ? 1.0
    : /metal|steel|roof/i.test(name) ? 0.58
    : /plaster|paint|concrete|stone|brick|terracotta|timber|burlap|curtain|sign/i.test(name) ? 0.54
    : 0.50;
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
    if (groundLeaf) color.multiply(new THREE.Color(0.58, 0.70, 0.52));
    else if (impostorLeaf) color.multiply(new THREE.Color(0.62, 0.74, 0.60));
    else color.multiply(new THREE.Color(0.88, 0.97, 0.80));
    material.roughness = Math.max(material.roughness, 0.94);
  } else if (!graded && /plaster|curtain/i.test(name)) {
    color.multiply(new THREE.Color(0.95, 0.93, 0.89));
    material.roughness = Math.max(material.roughness, 0.86);
  } else if (/paint|sign/i.test(name) && luminance > 0.55) {
    color.multiplyScalar(0.88);
  } else if (!graded && /concrete|stone/i.test(name)) {
    color.multiply(new THREE.Color(0.84, 0.83, 0.80));
    material.roughness = Math.max(material.roughness, 0.92);
  } else if (!graded && /roof/i.test(name)) {
    color.multiply(new THREE.Color(0.88, 0.86, 0.84));
    material.roughness = Math.max(material.roughness, 0.78);
  } else if (!graded && /bark|timber/i.test(name)) {
    color.multiply(new THREE.Color(0.82, 0.78, 0.72));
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
    material.map.anisotropy = Math.max(material.map.anisotropy, 8);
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
      material.emissive.setRGB(0.30, 0.30, 0.30);
      material.emissiveMap = material.map;
    }
    leafMaterials.add(material);
    material.transparent = false;
    material.depthWrite = true;
    // Vegetation v2 wind and translucency. Authored convention from
    // vegetation_kit.py: uv v runs base 0 to tip 1 on every leaf spray
    // card, grass blade and palm or fern leaflet strip, so uv.y is the
    // per card wind weight (tips move, bases stay pinned) on top of the
    // height sway. Impostor cards keep height sway only, since their uv
    // spans a whole silhouette. The fragment rim term is a backlight
    // approximation: leaf edges lift toward sky value instead of going
    // black on the shade side, paired with the pale underside vertex
    // colour baked into the assets. Impostors skip the rim so far
    // silhouettes do not halo.
    const groundWind = groundLeaf || /grass|fern|flower/i.test(name);
    const strength = groundWind ? 0.065 : /palm/i.test(name) ? 0.055 : 0.034;
    const flutter = groundWind ? 0.045 : /palm/i.test(name) ? 0.032 : 0.018;
    const topHeight = groundWind ? 1.2 : 9;
    material.defines = { ...material.defines, USE_UV: "" };
    material.onBeforeCompile = (shader) => {
      shader.uniforms.uAuthoredWindTime = windUniform;
      shader.vertexShader = `uniform float uAuthoredWindTime;\n${shader.vertexShader.replace(
        "#include <begin_vertex>",
        `#include <begin_vertex>
        #ifdef USE_INSTANCING
          vec4 authoredWorld = instanceMatrix * vec4(transformed, 1.0);
        #else
          vec4 authoredWorld = vec4(transformed, 1.0);
        #endif
        float authoredHeight = clamp(position.y / ${topHeight.toFixed(2)}, 0.0, 1.0);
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
      if (!impostorLeaf) {
        shader.fragmentShader = shader.fragmentShader.replace(
          "#include <emissivemap_fragment>",
          `#include <emissivemap_fragment>
          float authoredRim = pow(1.0 - abs(dot(normalize(vViewPosition), normal)), 2.0);
          totalEmissiveRadiance += diffuseColor.rgb * authoredRim * 0.16;`
        );
      }
    };
    material.customProgramCacheKey = () =>
      `authored-wind-v2-${name}-${strength}-${flutter}-${topHeight}-${impostorLeaf}`;
  }
  if (/glass/i.test(name)) {
    material.transparent = true;
    material.opacity = Math.min(material.opacity || 0.66, 0.68);
    material.depthWrite = false;
    material.roughness = Math.min(material.roughness, 0.18);
    material.envMapIntensity = 1.0;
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
}

function collectSourcePrims(template: THREE.Group): SourcePrim[] {
  template.updateMatrixWorld(true);
  const rootInverse = new THREE.Matrix4().copy(template.matrixWorld).invert();
  const prims: SourcePrim[] = [];
  template.traverse((node) => {
    if (!(node instanceof THREE.Mesh)) return;
    const matrix = new THREE.Matrix4().multiplyMatrices(rootInverse, node.matrixWorld);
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
          name: node.name
        });
      }
    } else {
      const material = Array.isArray(node.material) ? node.material[0] : node.material;
      if (material) {
        prims.push({ geometry: node.geometry, range: null, material, matrix, name: node.name });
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
  Curtain: [0.72, 0.66, 0.55],
  DoorPaint: [0.30, 0.42, 0.44],
  TimberVert: [0.42, 0.32, 0.22],
  Burlap: [0.62, 0.52, 0.38],
  Sign: [0.36, 0.28, 0.20],
  LampGlow: [1.0, 0.78, 0.48],
  Bark: [0.34, 0.26, 0.19]
};

function primMergeKey(material: THREE.Material, templateName = ""): string {
  if (!(material instanceof THREE.MeshStandardMaterial)) return `own:${material.uuid}`;
  const emissive = material.emissiveIntensity > 0.05 &&
    (material.emissive.r + material.emissive.g + material.emissive.b) > 0.04;
  if (material.transparent || material.alphaTest > 0) {
    return `own:${material.uuid}`;
  }
  // LampGlow merges flat at LOD1 (warm tint, no emissive pass) and
  // shrub Bark merges flat; CurtainWarm keeps its emissive windows.
  if (DETAIL_FLAT_TINTS[material.name] &&
    (/lod1/i.test(templateName) || /props/i.test(templateName) ||
      (material.name === "Bark" && /shrub/i.test(templateName)))) {
    return `flat:${material.side}`;
  }
  if (emissive) return `own:${material.uuid}`;
  if (material.map) {
    return `map:${material.map.uuid}:${material.normalMap?.uuid ?? "-"}:` +
      `${material.roughnessMap?.uuid ?? "-"}:${material.side}`;
  }
  return `flat:${material.side}`;
}

/** Manual merge of position, normal, uv and color with the graded
 *  material color baked into vertex color. Returns null when a prim
 *  carries attributes this merge does not understand, so the caller can
 *  fall back to the unmerged prim. */
function mergePrims(
  prims: SourcePrim[],
  bakeColor: (material: THREE.Material) => THREE.Color,
  positionOnly = false
): THREE.BufferGeometry | null {
  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const colors: number[] = [];
  const indices: number[] = [];
  const vertex = new THREE.Vector3();
  const normal = new THREE.Vector3();
  const normalMatrix = new THREE.Matrix3();
  for (const prim of prims) {
    const geo = prim.geometry;
    const pos = geo.attributes.position as THREE.BufferAttribute | undefined;
    if (!pos) return null;
    const nor = geo.attributes.normal as THREE.BufferAttribute | undefined;
    const uv = geo.attributes.uv as THREE.BufferAttribute | undefined;
    const col = geo.attributes.color as THREE.BufferAttribute | undefined;
    const tint = bakeColor(prim.material);
    normalMatrix.getNormalMatrix(prim.matrix);
    // Compact to vertices the prim index range actually references: a
    // building GLB is one mesh whose 17 groups share one vertex buffer,
    // so copying the whole buffer per prim would inflate it 17 times.
    const index = geo.index;
    const start = prim.range ? prim.range.start : 0;
    const count = prim.range ? prim.range.count : (index ? index.count : pos.count);
    const remap = new Map<number, number>();
    const order: number[] = [];
    for (let i = 0; i < count; i++) {
      const sourceIndex = index ? index.getX(start + i) : start + i;
      if (!remap.has(sourceIndex)) {
        remap.set(sourceIndex, order.length);
        order.push(sourceIndex);
      }
    }
    const base = positions.length / 3;
    for (const i of order) {
      vertex.fromBufferAttribute(pos, i).applyMatrix4(prim.matrix);
      positions.push(vertex.x, vertex.y, vertex.z);
      if (!positionOnly) {
        if (nor) {
          normal.fromBufferAttribute(nor, i).applyMatrix3(normalMatrix).normalize();
          normals.push(normal.x, normal.y, normal.z);
        } else {
          normals.push(0, 1, 0);
        }
        uvs.push(uv ? uv.getX(i) : 0, uv ? uv.getY(i) : 0);
        colors.push(
          (col ? col.getX(i) : 1) * tint.r,
          (col ? col.getY(i) : 1) * tint.g,
          (col ? col.getZ(i) : 1) * tint.b
        );
      }
    }
    for (let i = 0; i < count; i++) {
      const sourceIndex = index ? index.getX(start + i) : start + i;
      indices.push(base + (remap.get(sourceIndex) as number));
    }
  }
  const merged = new THREE.BufferGeometry();
  merged.setAttribute("position", new THREE.BufferAttribute(new Float32Array(positions), 3));
  if (!positionOnly) {
    merged.setAttribute("normal", new THREE.BufferAttribute(new Float32Array(normals), 3));
    merged.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(uvs), 2));
    merged.setAttribute("color", new THREE.BufferAttribute(new Float32Array(colors), 3));
  }
  merged.setIndex(indices);
  merged.computeBoundingSphere();
  return merged;
}

function mergedTemplate(template: THREE.Group): MergedTemplate {
  const cached = mergedCache.get(template);
  if (cached) return cached;
  const prims = collectSourcePrims(template);
  // Grade a clone of each distinct material once, then bake its color.
  const graded = new Map<THREE.Material, THREE.Material>();
  const gradeOf = (material: THREE.Material, geometry?: THREE.BufferGeometry): THREE.Material => {
    let entry = graded.get(material);
    if (!entry) {
      entry = material.clone();
      enhanceMaterial(entry, geometry, template.name);
      graded.set(material, entry);
    }
    return entry;
  };
  const buckets = new Map<string, SourcePrim[]>();
  for (const prim of prims) {
    const key = primMergeKey(gradeOf(prim.material, prim.geometry), template.name);
    const list = buckets.get(key) ?? [];
    list.push(prim);
    buckets.set(key, list);
  }
  const parts: MergedPart[] = [];
  for (const [key, list] of buckets) {
    const first = gradeOf(list[0].material, list[0].geometry);
    const geometry = mergePrims(list, (material) => {
      const detailTint = DETAIL_FLAT_TINTS[material.name];
      if (detailTint && key.startsWith("flat:") &&
        material instanceof THREE.MeshStandardMaterial && material.map) {
        return new THREE.Color(detailTint[0], detailTint[1], detailTint[2]);
      }
      const gradedMaterial = gradeOf(material);
      return gradedMaterial instanceof THREE.MeshStandardMaterial
        ? gradedMaterial.color
        : new THREE.Color(1, 1, 1);
    });
    if (!geometry) continue;
    const material = first.clone();
    if (material instanceof THREE.MeshStandardMaterial) {
      // Color now lives in vertex color; keep map, roughness, alpha and
      // wind shader from the representative material of the bucket.
      material.color.setRGB(1, 1, 1);
      material.vertexColors = true;
      if (key.startsWith("flat:")) {
        material.roughness = Math.max(material.roughness, 0.86);
        material.metalness = 0;
        material.envMapIntensity = 0.5;
      }
      // Material.clone drops onBeforeCompile, so leaf parts would lose
      // the wind shader. Re-enhance leaf clones; the graded flag in
      // userData survives cloning, so color grading does not reapply
      // on top of the baked vertex color.
      if (isLeafMaterial(material.name)) {
        enhanceMaterial(material, geometry, template.name);
        material.color.setRGB(1, 1, 1);
        material.vertexColors = true;
      }
      material.needsUpdate = true;
    }
    const names = [...new Set(list.map((prim) =>
      prim.material.name || prim.name || template.name))];
    parts.push({ geometry, material, name: names.join("+") });
  }
  // Shadow proxy only pays when the prim count is high (buildings and
  // props clusters). Trees keep per prim casting so leaf alpha shadows
  // stay cut out instead of solid card silhouettes.
  let shadowProxy: THREE.BufferGeometry | null = null;
  if (prims.length >= 5) {
    const opaque = prims.filter((prim) => {
      const material = gradeOf(prim.material);
      return !(material instanceof THREE.MeshStandardMaterial) ||
        (!material.transparent && material.alphaTest <= 0);
    });
    shadowProxy = mergePrims(opaque, () => new THREE.Color(1, 1, 1), true);
  }
  const result: MergedTemplate = { parts, shadowProxy, primCount: prims.length };
  mergedCache.set(template, result);
  return result;
}

const shadowProxyMaterial = new THREE.MeshBasicMaterial({
  colorWrite: false,
  depthWrite: false
});

/**
 * Instance a GLB across placements with draw architecture: prims merge
 * by shared map or flat color into a handful of instanced parts per
 * cell (farmhouse 17 prims to about 10 parts), and multi material
 * templates cast shadows through one merged layer 1 proxy instead of
 * replaying every material group into the shadow map. The sun shadow
 * camera must enable layer 1 (world.ts does); the main camera never
 * sees the proxy.
 */
export function instantiateAuthoredModel(
  template: THREE.Group,
  placements: AuthoredPlacement[],
  options: { castShadow?: boolean; receiveShadow?: boolean; name?: string } = {}
): THREE.Group {
  const group = new THREE.Group();
  group.name = options.name ?? `${template.name}-instances`;
  if (placements.length === 0) return group;
  const merged = mergedTemplate(template);
  const castShadow = options.castShadow ?? true;
  const useProxy = castShadow && merged.shadowProxy !== null;
  const placementMatrix = new THREE.Matrix4();
  const quaternion = new THREE.Quaternion();
  const euler = new THREE.Euler();
  const scale = new THREE.Vector3();
  const matrices = placements.map((placement) => {
    euler.set(placement.leanX ?? 0, placement.rotationY ?? 0, placement.leanZ ?? 0, "YXZ");
    quaternion.setFromEuler(euler);
    if (typeof placement.scale === "number") scale.setScalar(placement.scale);
    else if (placement.scale) scale.copy(placement.scale);
    else scale.setScalar(1);
    return new THREE.Matrix4().compose(placement.position, quaternion, scale);
  });
  const fill = (instanced: THREE.InstancedMesh, withColor: boolean): void => {
    matrices.forEach((matrix, index) => {
      instanced.setMatrixAt(index, matrix);
      if (withColor && placements[index].color) {
        instanced.setColorAt(index, placements[index].color as THREE.Color);
      }
    });
    instanced.instanceMatrix.needsUpdate = true;
    if (instanced.instanceColor) instanced.instanceColor.needsUpdate = true;
    instanced.computeBoundingSphere();
  };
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
    instanced.receiveShadow = options.receiveShadow ?? true;
    fill(instanced, true);
    group.add(instanced);
  }
  if (useProxy && merged.shadowProxy) {
    const proxy = new THREE.InstancedMesh(
      merged.shadowProxy, shadowProxyMaterial, placements.length);
    proxy.name = `${template.name}:shadowproxy`;
    proxy.castShadow = true;
    proxy.userData.baseCastShadow = true;
    proxy.receiveShadow = false;
    proxy.layers.set(1);
    fill(proxy, false);
    group.add(proxy);
  }
  group.userData.authoredPrimCount = merged.primCount;
  group.userData.authoredPartCount = merged.parts.length;
  return group;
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
