import * as THREE from "three";
import { ROAD_HALF_WIDTH, TRACK_LENGTH, TRACK_SAMPLES, heightOnTrack, sampleAtDistance, type TrackSample } from "../sim/track.js";
import type { QualityProfile } from "../sim/quality.js";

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

const clamp = (v: number, min: number, max: number) => Math.max(min, Math.min(max, v));
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
const smoothstep = (a: number, b: number, v: number) => {
  const t = clamp((v - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};

interface NearestTrack { sample: TrackSample; distance: number; lateral: number }

const TRACK_GRID = new Map<string, TrackSample[]>();
for (let i = 0; i < TRACK_SAMPLES.length; i += 3) {
  const sample = TRACK_SAMPLES[i];
  const key = `${Math.floor(sample.x / 40)}:${Math.floor(sample.z / 40)}`;
  const list = TRACK_GRID.get(key) ?? [];
  list.push(sample);
  TRACK_GRID.set(key, list);
}

function nearestTrackCoarse(x: number, z: number, forTerrain = false): NearestTrack {
  let best = TRACK_SAMPLES[0];
  let bestDistance = Number.POSITIVE_INFINITY;
  let bestScore = Number.POSITIVE_INFINITY;
  const cellX = Math.floor(x / 40);
  const cellZ = Math.floor(z / 40);
  for (let gx = cellX - 3; gx <= cellX + 3; gx++) {
    for (let gz = cellZ - 3; gz <= cellZ + 3; gz++) {
      const list = TRACK_GRID.get(`${gx}:${gz}`);
      if (!list) continue;
      for (const sample of list) {
        const distance = Math.hypot(x - sample.x, z - sample.z);
        // Near switchbacks two road levels can both be close. For terrain
        // grading the lower road must win, or the upper segment grows a
        // soil wedge across the lower ribbon.
        const score = forTerrain && distance < 95 ? sample.y + distance * 0.55 : distance;
        if (score < bestScore) {
          bestScore = score;
          bestDistance = distance;
          best = sample;
        }
      }
    }
  }
  if (!Number.isFinite(bestDistance)) {
    for (let i = 0; i < TRACK_SAMPLES.length; i += 10) {
      const sample = TRACK_SAMPLES[i];
      const distance = Math.hypot(x - sample.x, z - sample.z);
      if (distance < bestDistance) {
        bestDistance = distance;
        best = sample;
      }
    }
  }
  const lateral = (x - best.x) * best.nx + (z - best.z) * best.nz;
  return { sample: best, distance: bestDistance, lateral };
}

export function terrainHeight(x: number, z: number): number {
  const radial = Math.hypot(x / 620, z / 520);
  const island = smoothstep(1.18, 0.62, radial);
  const volcano = 118 * Math.exp(-((x + 80) ** 2 + (z + 430) ** 2) / (2 * 260 ** 2));
  const ridge = 42 * Math.exp(-((x - 40) ** 2) / (2 * 360 ** 2)) * smoothstep(180, -260, z);
  const hills = 9 * Math.sin(x * 0.011 + z * 0.006) + 6 * Math.sin(x * -0.017 + z * 0.013) + 3 * Math.sin((x + z) * 0.031);
  let height = -3 + island * (7 + volcano + ridge + hills);
  // Harbor basin and southern beach stay low and readable from spawn.
  const harbor = smoothstep(330, 190, z) * smoothstep(430, 180, Math.abs(x + 40));
  height = lerp(height, 0.6, harbor * 0.72);

  const near = nearestTrackCoarse(x, z, true);
  const roadHeight = near.sample.y - 0.24 - Math.max(0, near.distance - 10) * 0.09;
  const blend = smoothstep(58, 18, near.distance);
  let result = lerp(height, roadHeight, blend);
  // Hard cap beside the true nearest ribbon. Without it, a terrain triangle
  // graded for an upper switchback can still slice across the lower road.
  const nearest = nearestTrackCoarse(x, z);
  if (nearest.distance < 26) {
    const cap = nearest.sample.y - 0.18 + Math.max(0, nearest.distance - 9) * 0.22;
    result = Math.min(result, cap);
  }
  return result;
}

function canvasTexture(width: number, height: number, draw: (ctx: CanvasRenderingContext2D) => void): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (ctx) draw(ctx);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.wrapS = THREE.RepeatWrapping;
  texture.wrapT = THREE.RepeatWrapping;
  texture.generateMipmaps = true;
  texture.minFilter = THREE.LinearMipmapLinearFilter;
  return texture;
}

function roadTexture(anisotropy: number): THREE.CanvasTexture {
  const texture = canvasTexture(256, 256, (ctx) => {
    ctx.fillStyle = "#77716b";
    ctx.fillRect(0, 0, 256, 256);
    // Gravel shoulders outside the paved ribbon.
    ctx.fillStyle = "#9a8468";
    ctx.fillRect(0, 0, 27, 256);
    ctx.fillRect(229, 0, 27, 256);
    ctx.fillStyle = "#3d4145";
    ctx.fillRect(27, 0, 202, 256);
    const random = mulberry(481516);
    for (let i = 0; i < 5200; i++) {
      const shade = 48 + Math.floor(random() * 48);
      ctx.fillStyle = `rgb(${shade},${shade + 2},${shade + 5})`;
      ctx.fillRect(27 + random() * 202, random() * 256, 1.4, 1.4);
    }
    for (let i = 0; i < 900; i++) {
      const shade = 112 + Math.floor(random() * 70);
      ctx.fillStyle = `rgb(${shade},${shade - 12},${shade - 34})`;
      ctx.fillRect(random() < 0.5 ? random() * 27 : 229 + random() * 27, random() * 256, 1.6, 1.6);
    }
    ctx.fillStyle = "#e8e2d2";
    ctx.fillRect(34, 0, 4, 256);
    ctx.fillRect(218, 0, 4, 256);
    ctx.fillStyle = "#f4c95d";
    ctx.fillRect(125, 12, 6, 92);
    ctx.fillRect(125, 152, 6, 92);
    // Tire polish bands.
    ctx.fillStyle = "rgba(18,20,22,0.18)";
    ctx.fillRect(67, 0, 34, 256);
    ctx.fillRect(155, 0, 34, 256);
  });
  texture.anisotropy = anisotropy;
  return texture;
}

function signTexture(): THREE.CanvasTexture {
  return canvasTexture(256, 128, (ctx) => {
    ctx.fillStyle = "#17333d";
    ctx.fillRect(0, 0, 256, 128);
    ctx.strokeStyle = "#f2e7c9";
    ctx.lineWidth = 8;
    ctx.strokeRect(6, 6, 244, 116);
    ctx.strokeStyle = "#ffb454";
    ctx.lineWidth = 18;
    ctx.lineCap = "round";
    for (const x of [48, 112, 176]) {
      ctx.beginPath();
      ctx.moveTo(x, 28);
      ctx.lineTo(x + 34, 64);
      ctx.lineTo(x, 100);
      ctx.stroke();
    }
  });
}

function bannerTexture(): THREE.CanvasTexture {
  return canvasTexture(1024, 128, (ctx) => {
    ctx.fillStyle = "#10222b";
    ctx.fillRect(0, 0, 1024, 128);
    ctx.fillStyle = "#ffb454";
    ctx.fillRect(0, 104, 1024, 10);
    ctx.fillStyle = "#f4f1e6";
    ctx.font = "900 64px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("ARCA SPORT", 512, 54);
  });
}

function lighthouseTexture(): THREE.CanvasTexture {
  const texture = canvasTexture(128, 256, (ctx) => {
    for (let i = 0; i < 6; i++) {
      ctx.fillStyle = i % 2 ? "#e8e0cf" : "#b84a3c";
      ctx.fillRect(0, i * 43, 128, 43);
    }
  });
  texture.wrapS = THREE.RepeatWrapping;
  return texture;
}

interface InstanceSpec {
  x: number;
  y: number;
  z: number;
  scale: number;
  scaleY?: number;
  rotation: number;
  color?: THREE.Color;
}

export class World {
  readonly group = new THREE.Group();
  readonly sun: THREE.DirectionalLight;
  private qualityMeshes: Array<{ mesh: THREE.InstancedMesh; full: number }> = [];
  private sea: THREE.Mesh;
  private cloudGroup = new THREE.Group();
  private lighthouseLamp: THREE.Mesh;
  private roadMaterial: THREE.MeshStandardMaterial;

  constructor(profile: QualityProfile) {
    const sceneFog = new THREE.Fog(0xb9cdc4, 330, 1280);
    this.group.userData.fog = sceneFog;

    const sky = new THREE.Mesh(
      new THREE.SphereGeometry(1450, 24, 12),
      new THREE.ShaderMaterial({
        side: THREE.BackSide,
        depthWrite: false,
        uniforms: {
          top: { value: new THREE.Color(0x5f9fc4) },
          horizon: { value: new THREE.Color(0xe8cf9f) },
          bottom: { value: new THREE.Color(0x9db8ad) }
        },
        vertexShader: "varying vec3 vWorld; void main(){ vWorld=(modelMatrix*vec4(position,1.0)).xyz; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0); }",
        fragmentShader: `
          uniform vec3 top;
          uniform vec3 horizon;
          uniform vec3 bottom;
          varying vec3 vWorld;
          void main() {
            float h = normalize(vWorld).y;
            vec3 c = h > 0.05
              ? mix(horizon, top, smoothstep(0.05, 0.58, h))
              : mix(bottom, horizon, smoothstep(-0.18, 0.05, h));
            gl_FragColor = vec4(c, 1.0);
            #include <tonemapping_fragment>
            #include <colorspace_fragment>
          }`
      })
    );
    sky.renderOrder = -10;
    this.group.add(sky);

    const hemisphere = new THREE.HemisphereLight(0xcfe6ef, 0x5d6b4c, 1.65);
    this.group.add(hemisphere);
    this.sun = new THREE.DirectionalLight(0xffdfae, 3.1);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(profile.shadowMap, profile.shadowMap);
    this.sun.shadow.camera.near = 10;
    this.sun.shadow.camera.far = 340;
    this.sun.shadow.bias = -0.00035;
    this.sun.shadow.normalBias = 0.55;
    this.group.add(this.sun);
    this.group.add(this.sun.target);

    this.sea = this.buildSea();
    this.group.add(this.sea);
    this.group.add(this.buildTerrain());
    this.roadMaterial = new THREE.MeshStandardMaterial({
      map: roadTexture(profile.anisotropy),
      vertexColors: true,
      roughness: 0.88,
      metalness: 0.02
    });
    this.group.add(this.buildRoad());
    this.buildBarriers();
    this.buildVegetation();
    this.buildHarbor();
    this.buildBridgeDetails();
    this.buildSignsAndGantries();
    this.lighthouseLamp = this.buildLighthouse();
    this.buildMountainsAndClouds();
    this.setQuality(profile);
  }

  private buildSea(): THREE.Mesh {
    const material = new THREE.MeshStandardMaterial({
      color: 0x2d7f8c,
      roughness: 0.32,
      metalness: 0.08,
      transparent: true,
      opacity: 0.92
    });
    const sea = new THREE.Mesh(new THREE.PlaneGeometry(2600, 2200, 1, 1), material);
    sea.rotation.x = -Math.PI / 2;
    sea.position.y = -0.55;
    sea.receiveShadow = false;
    return sea;
  }

  private buildTerrain(): THREE.Mesh {
    const width = 1240;
    const depth = 1040;
    const segX = 170;
    const segZ = 142;
    const geometry = new THREE.PlaneGeometry(width, depth, segX, segZ);
    geometry.rotateX(-Math.PI / 2);
    const position = geometry.attributes.position as THREE.BufferAttribute;
    const colors = new Float32Array(position.count * 3);
    const grass = new THREE.Color(0x5f7f45);
    const dryGrass = new THREE.Color(0x8a9158);
    const coffee = new THREE.Color(0x405c38);
    const rock = new THREE.Color(0x5b554e);
    const sand = new THREE.Color(0xc9ad7d);
    const ash = new THREE.Color(0x4a4642);
    const color = new THREE.Color();
    const heights = new Float32Array(position.count);
    for (let i = 0; i < position.count; i++) {
      heights[i] = terrainHeight(position.getX(i), position.getZ(i));
      position.setY(i, heights[i]);
    }
    const row = segX + 1;
    for (let i = 0; i < position.count; i++) {
      const x = position.getX(i);
      const z = position.getZ(i);
      const y = heights[i];
      const right = heights[Math.min(position.count - 1, i + 1)];
      const below = heights[Math.min(position.count - 1, i + row)];
      const slope = Math.abs(right - y) + Math.abs(below - y);
      const noise = 0.5 + 0.5 * Math.sin(x * 0.055 + Math.sin(z * 0.041) * 2.1);
      const grain = 0.5 + 0.5 * Math.sin(x * 1.37 + z * 2.11) * Math.sin(x * -0.73 + z * 1.19);
      color.copy(grass).lerp(dryGrass, noise * 0.48 + grain * 0.18);
      if (y > 34 && z < 80) {
        const rows = 0.5 + 0.5 * Math.sin((x + z * 0.42) * 0.52);
        color.lerp(coffee, 0.30 + rows * 0.28);
      }
      if (y < 2.2) color.lerp(sand, smoothstep(2.2, -0.5, y));
      if (slope > 3.4) color.lerp(rock, clamp((slope - 3.4) / 7, 0, 0.85));
      if (y > 82) color.lerp(ash, smoothstep(82, 125, y) * 0.65);
      colors[i * 3] = color.r;
      colors[i * 3 + 1] = color.g;
      colors[i * 3 + 2] = color.b;
    }
    geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    geometry.computeVertexNormals();
    const terrain = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.96, metalness: 0 }));
    terrain.receiveShadow = true;
    terrain.castShadow = false;
    return terrain;
  }

  private buildRoad(): THREE.Group {
    const offsets = [-7.2, -5.55, -3.7, 0, 3.7, 5.55, 7.2];
    const step = 3;
    // One duplicated seam row keeps road UV continuous across start/finish.
    const rows = Math.floor(TRACK_SAMPLES.length / step) + 1;
    const positions = new Float32Array(rows * offsets.length * 3);
    const uvs = new Float32Array(rows * offsets.length * 2);
    const colors = new Float32Array(rows * offsets.length * 3);
    const indices: number[] = [];
    const tint = new THREE.Color();
    for (let row = 0; row < rows; row++) {
      const sample = TRACK_SAMPLES[(row * step) % TRACK_SAMPLES.length];
      const fraction = sample.s / TRACK_LENGTH;
      if (sample.surface === "concrete") tint.set(0xd8d2c4);
      else if (sample.surface === "gravel") tint.set(0xc7a878);
      else if (sample.surface === "dirt") tint.set(0xa9825f);
      else tint.set(0xffffff);
      // Subtle baked AO at the ribbon edges grounds the road in the terrain.
      for (let col = 0; col < offsets.length; col++) {
        const offset = offsets[col];
        const index = row * offsets.length + col;
        positions[index * 3] = sample.x + sample.nx * offset;
        positions[index * 3 + 1] = heightOnTrack(sample, offset) - 0.015;
        positions[index * 3 + 2] = sample.z + sample.nz * offset;
        uvs[index * 2] = (offset + 7.2) / 14.4;
        uvs[index * 2 + 1] = row === rows - 1 ? TRACK_LENGTH / 15 : sample.s / 15;
        const edgeAo = col === 0 || col === offsets.length - 1 ? 0.72 : 1;
        colors[index * 3] = tint.r * edgeAo;
        colors[index * 3 + 1] = tint.g * edgeAo;
        colors[index * 3 + 2] = tint.b * edgeAo;
      }
      if (row < rows - 1) {
        const nextRow = row + 1;
        for (let col = 0; col < offsets.length - 1; col++) {
          const a = row * offsets.length + col;
          const b = nextRow * offsets.length + col;
          indices.push(a, a + 1, b, b, a + 1, b + 1);
        }
      }
      void fraction;
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
    geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    geometry.setIndex(indices);
    geometry.computeVertexNormals();
    this.roadMaterial.polygonOffset = true;
    this.roadMaterial.polygonOffsetFactor = -2;
    this.roadMaterial.polygonOffsetUnits = -2;
    const road = new THREE.Mesh(geometry, this.roadMaterial);
    road.receiveShadow = true;
    road.castShadow = false;

    // Shoulder apron masks terrain triangles crossing the ribbon and gives
    // the circuit a graded dirt to grass edge on both sides.
    const apronOffsets = [-13, -10, -8.2, -7.15, 7.15, 8.2, 10, 13];
    const apronPositions = new Float32Array(rows * apronOffsets.length * 3);
    const apronColors = new Float32Array(rows * apronOffsets.length * 3);
    const apronIndices: number[] = [];
    const dirt = new THREE.Color(0x8a7350);
    const dry = new THREE.Color(0x7d8a52);
    const grass = new THREE.Color(0x5d7d43);
    const apronColor = new THREE.Color();
    for (let row = 0; row < rows; row++) {
      const sample = TRACK_SAMPLES[(row * step) % TRACK_SAMPLES.length];
      for (let col = 0; col < apronOffsets.length; col++) {
        const offset = apronOffsets[col];
        const abs = Math.abs(offset);
        const drop = abs > 11 ? 0.95 : abs > 9 ? 0.38 : 0.10;
        const index = row * apronOffsets.length + col;
        const apronX = sample.x + sample.nx * offset;
        const apronZ = sample.z + sample.nz * offset;
        const roadY = sample.y + Math.sin(sample.bank) * clamp(offset, -8, 8);
        apronPositions[index * 3] = apronX;
        apronPositions[index * 3 + 1] = abs < 8
          ? roadY - drop
          : Math.min(terrainHeight(apronX, apronZ) + 0.06, roadY - 0.30);
        apronPositions[index * 3 + 2] = apronZ;
        apronColor.copy(abs < 8 ? dirt : abs < 10.5 ? dry : grass);
        const variation = 0.94 + 0.06 * Math.sin(row * 1.7 + col * 2.3);
        apronColors[index * 3] = apronColor.r * variation;
        apronColors[index * 3 + 1] = apronColor.g * variation;
        apronColors[index * 3 + 2] = apronColor.b * variation;
      }
      if (row < rows - 1) {
        const nextRow = row + 1;
        for (const col of [0, 1, 2, 4, 5, 6]) {
          const a = row * apronOffsets.length + col;
          const b = nextRow * apronOffsets.length + col;
          apronIndices.push(a, a + 1, b, b, a + 1, b + 1);
        }
      }
    }
    const apronGeometry = new THREE.BufferGeometry();
    apronGeometry.setAttribute("position", new THREE.BufferAttribute(apronPositions, 3));
    apronGeometry.setAttribute("color", new THREE.BufferAttribute(apronColors, 3));
    apronGeometry.setIndex(apronIndices);
    apronGeometry.computeVertexNormals();
    const apron = new THREE.Mesh(
      apronGeometry,
      new THREE.MeshStandardMaterial({
        vertexColors: true,
        roughness: 0.98,
        metalness: 0,
        polygonOffset: true,
        polygonOffsetFactor: -1,
        polygonOffsetUnits: -1
      })
    );
    apron.receiveShadow = true;
    apron.castShadow = false;

    const group = new THREE.Group();
    group.add(apron, road);
    return group;
  }

  private addInstanced(
    geometry: THREE.BufferGeometry,
    material: THREE.Material,
    specs: InstanceSpec[],
    options: { castShadow?: boolean; receiveShadow?: boolean; qualityScaled?: boolean; regional?: boolean } = {}
  ): void {
    if (specs.length === 0) return;
    const groups = new Map<string, InstanceSpec[]>();
    for (const spec of specs) {
      const key = options.regional === false ? "all" : `${spec.x >= 0 ? 1 : 0}:${spec.z >= 0 ? 1 : 0}`;
      const list = groups.get(key) ?? [];
      list.push(spec);
      groups.set(key, list);
    }
    const matrix = new THREE.Matrix4();
    const quaternion = new THREE.Quaternion();
    const euler = new THREE.Euler();
    const scale = new THREE.Vector3();
    const position = new THREE.Vector3();
    for (const list of groups.values()) {
      const mesh = new THREE.InstancedMesh(geometry, material, list.length);
      list.forEach((spec, i) => {
        euler.set(0, spec.rotation, 0);
        quaternion.setFromEuler(euler);
        position.set(spec.x, spec.y, spec.z);
        scale.set(spec.scale, spec.scaleY ?? spec.scale, spec.scale);
        matrix.compose(position, quaternion, scale);
        mesh.setMatrixAt(i, matrix);
        if (spec.color) mesh.setColorAt(i, spec.color);
      });
      mesh.instanceMatrix.needsUpdate = true;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
      mesh.castShadow = options.castShadow ?? false;
      mesh.receiveShadow = options.receiveShadow ?? true;
      mesh.frustumCulled = true;
      this.group.add(mesh);
      if (options.qualityScaled) this.qualityMeshes.push({ mesh, full: list.length });
    }
  }

  private buildBarriers(): void {
    const rails: InstanceSpec[] = [];
    const posts: InstanceSpec[] = [];
    const red = new THREE.Color(0xb84a3c);
    const white = new THREE.Color(0xe9e2d2);
    for (let i = 0; i < TRACK_SAMPLES.length; i += 3) {
      const sample = TRACK_SAMPLES[i];
      const fraction = sample.s / TRACK_LENGTH;
      const bridge = fraction > 0.16 && fraction < 0.255;
      const hairpin = fraction > 0.545 && fraction < 0.64;
      const cliff = sample.y > 58 && Math.abs(sample.curvature) > 0.0035;
      if (!bridge && !hairpin && !cliff) continue;
      for (const side of [-1, 1]) {
        const offset = side * (sample.corridorHalf + 0.28);
        rails.push({
          x: sample.x + sample.nx * offset,
          y: heightOnTrack(sample, offset) + 0.48,
          z: sample.z + sample.nz * offset,
          scale: 1,
          rotation: -sample.heading,
          color: Math.floor(i / 3) % 2 ? red : white
        });
        if (i % 6 === 0) {
          posts.push({
            x: sample.x + sample.nx * offset,
            y: heightOnTrack(sample, offset) + 0.25,
            z: sample.z + sample.nz * offset,
            scale: 1,
            rotation: -sample.heading
          });
        }
      }
    }
    const railGeometry = new THREE.BoxGeometry(4.15, 0.42, 0.18);
    const railMaterial = new THREE.MeshStandardMaterial({ roughness: 0.62, metalness: 0.08 });
    this.addInstanced(railGeometry, railMaterial, rails, { castShadow: false });
    this.addInstanced(
      new THREE.BoxGeometry(0.16, 0.62, 0.16),
      new THREE.MeshStandardMaterial({ color: 0x4b4f52, roughness: 0.7, metalness: 0.35 }),
      posts,
      { castShadow: false }
    );
  }

  private buildVegetation(): void {
    const random = mulberry(20261225);
    const pines: InstanceSpec[] = [];
    const trunks: InstanceSpec[] = [];
    const coffee: InstanceSpec[] = [];
    const palms: InstanceSpec[] = [];
    const palmCrowns: InstanceSpec[] = [];
    const grass: InstanceSpec[] = [];
    const rocks: InstanceSpec[] = [];
    const pineColor = new THREE.Color();
    const coffeeColor = new THREE.Color();
    const grassColor = new THREE.Color();
    const rockColor = new THREE.Color();

    let attempts = 0;
    while ((pines.length < 620 || coffee.length < 850 || palms.length < 150 || rocks.length < 320) && attempts < 26000) {
      attempts++;
      const x = -560 + random() * 1120;
      const z = -470 + random() * 940;
      const near = nearestTrackCoarse(x, z);
      if (near.distance < 13 || near.distance > 300) continue;
      const y = terrainHeight(x, z);
      if (y < 1.2) continue;
      const roll = random();
      if (y > 30 && z < 120 && pines.length < 620 && roll < 0.48) {
        const scale = 0.75 + random() * 0.9;
        pines.push({
          x, y: y + 4.4 * scale, z, scale, scaleY: scale * (1.05 + random() * 0.35), rotation: random() * Math.PI,
          color: pineColor.setHSL(0.31 + random() * 0.035, 0.38, 0.20 + random() * 0.09).clone()
        });
        trunks.push({ x, y: y + 1.5 * scale, z, scale, rotation: random() * Math.PI });
      } else if (y > 18 && y < 92 && coffee.length < 850 && roll < 0.82) {
        const scale = 0.65 + random() * 0.75;
        coffee.push({
          x, y: y + 0.55 * scale, z, scale, scaleY: scale * 0.62, rotation: random() * Math.PI,
          color: coffeeColor.setHSL(0.29 + random() * 0.04, 0.42, 0.18 + random() * 0.08).clone()
        });
      } else if (y < 24 && z > 40 && palms.length < 150 && roll < 0.92) {
        const scale = 0.8 + random() * 0.55;
        palms.push({ x, y: y + 2.6 * scale, z, scale, scaleY: scale, rotation: (random() - 0.5) * 0.35 });
        palmCrowns.push({
          x: x + Math.sin(palms[palms.length - 1].rotation) * 0.7,
          y: y + 5.5 * scale,
          z,
          scale: scale * 0.95,
          scaleY: scale * 0.52,
          rotation: random() * Math.PI
        });
      } else if (rocks.length < 320) {
        const scale = 0.45 + random() * 1.9;
        rocks.push({
          x, y: y + 0.25 * scale, z, scale, scaleY: scale * (0.55 + random() * 0.6), rotation: random() * Math.PI * 2,
          color: rockColor.setHSL(0.08, 0.08 + random() * 0.08, 0.24 + random() * 0.16).clone()
        });
      }
    }

    for (let i = 0; i < 1700; i++) {
      const sample = TRACK_SAMPLES[Math.floor(random() * TRACK_SAMPLES.length)];
      const side = random() < 0.5 ? -1 : 1;
      const offset = side * (8.2 + random() * 17);
      const x = sample.x + sample.nx * offset + (random() - 0.5) * 5;
      const z = sample.z + sample.nz * offset + (random() - 0.5) * 5;
      const y = terrainHeight(x, z);
      if (y < 0.5) continue;
      const scale = 0.55 + random() * 0.9;
      grass.push({
        x, y: y + 0.34 * scale, z, scale, scaleY: scale, rotation: random() * Math.PI,
        color: grassColor.setHSL(0.24 + random() * 0.06, 0.42, 0.24 + random() * 0.13).clone()
      });
    }

    this.addInstanced(
      new THREE.ConeGeometry(2.25, 7.4, 7),
      new THREE.MeshStandardMaterial({ roughness: 0.95, flatShading: true }),
      pines,
      { castShadow: true, qualityScaled: true }
    );
    this.addInstanced(
      new THREE.CylinderGeometry(0.22, 0.34, 3.2, 5),
      new THREE.MeshStandardMaterial({ color: 0x5b4230, roughness: 0.95 }),
      trunks,
      { castShadow: false, qualityScaled: true }
    );
    this.addInstanced(
      new THREE.IcosahedronGeometry(1.25, 0),
      new THREE.MeshStandardMaterial({ roughness: 0.96, flatShading: true }),
      coffee,
      { castShadow: false, qualityScaled: true }
    );
    this.addInstanced(
      new THREE.CylinderGeometry(0.24, 0.38, 5.4, 6),
      new THREE.MeshStandardMaterial({ color: 0x7a6248, roughness: 0.92 }),
      palms,
      { castShadow: true, qualityScaled: true }
    );
    this.addInstanced(
      new THREE.IcosahedronGeometry(2.05, 0),
      new THREE.MeshStandardMaterial({ color: 0x4d7d45, roughness: 0.95, flatShading: true }),
      palmCrowns,
      { castShadow: false, qualityScaled: true }
    );
    this.addInstanced(
      new THREE.ConeGeometry(0.42, 0.85, 4),
      new THREE.MeshStandardMaterial({ roughness: 0.98, flatShading: true }),
      grass,
      { castShadow: false, qualityScaled: true }
    );
    this.addInstanced(
      new THREE.DodecahedronGeometry(1, 0),
      new THREE.MeshStandardMaterial({ roughness: 0.98, flatShading: true }),
      rocks,
      { castShadow: true, qualityScaled: true }
    );
  }

  private box(
    size: [number, number, number],
    position: [number, number, number],
    material: THREE.Material,
    rotationY = 0,
    castShadow = true
  ): THREE.Mesh {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(...size), material);
    mesh.position.set(...position);
    mesh.rotation.y = rotationY;
    mesh.castShadow = castShadow;
    mesh.receiveShadow = true;
    this.group.add(mesh);
    return mesh;
  }

  private buildHarbor(): void {
    const wall = new THREE.MeshStandardMaterial({ color: 0xd8cfbc, roughness: 0.86 });
    const roof = new THREE.MeshStandardMaterial({ color: 0x8c4f3d, roughness: 0.82 });
    const steel = new THREE.MeshStandardMaterial({ color: 0x3d5963, roughness: 0.55, metalness: 0.45 });
    const warehouses: Array<[number, number, number, number]> = [
      [-150, 292, 54, 0.08], [-58, 306, 66, -0.04], [52, 298, 58, 0.03], [154, 282, 48, -0.12]
    ];
    for (const [x, z, width, rotation] of warehouses) {
      const y = terrainHeight(x, z);
      this.box([width, 13, 24], [x, y + 6.5, z], wall, rotation);
      const roofMesh = this.box([width + 3, 1.2, 17], [x, y + 14.2, z - 4.5], roof, rotation);
      roofMesh.rotation.x = 0.34;
      const roofMesh2 = this.box([width + 3, 1.2, 17], [x, y + 14.2, z + 4.5], roof, rotation);
      roofMesh2.rotation.x = -0.34;
    }

    const containers: InstanceSpec[] = [];
    const colors = [0xb84a3c, 0x2f6f7e, 0xd08a3e, 0x4d6b8a, 0x6d7f4d].map((c) => new THREE.Color(c));
    const random = mulberry(99173);
    for (let i = 0; i < 72; i++) {
      const x = -230 + random() * 470;
      const z = 252 + random() * 38;
      if (nearestTrackCoarse(x, z).distance < 18) continue;
      containers.push({
        x,
        y: terrainHeight(x, z) + 1.35 + (random() < 0.22 ? 2.7 : 0),
        z,
        scale: 1,
        rotation: (random() - 0.5) * 0.22,
        color: colors[Math.floor(random() * colors.length)]
      });
    }
    this.addInstanced(
      new THREE.BoxGeometry(7.2, 2.7, 2.6),
      new THREE.MeshStandardMaterial({ roughness: 0.68, metalness: 0.18 }),
      containers,
      { castShadow: true, regional: false }
    );

    // Harbor crane silhouette.
    const craneX = 96;
    const craneZ = 326;
    const craneY = terrainHeight(craneX, craneZ);
    this.box([1.4, 34, 1.4], [craneX - 12, craneY + 17, craneZ], steel);
    this.box([1.4, 34, 1.4], [craneX + 12, craneY + 17, craneZ], steel);
    this.box([58, 1.5, 1.5], [craneX + 8, craneY + 34, craneZ], steel);
    this.box([0.35, 18, 0.35], [craneX + 28, craneY + 25, craneZ], steel, 0, false);
    this.box([7, 2.6, 2.6], [craneX + 28, craneY + 15, craneZ], new THREE.MeshStandardMaterial({ color: 0xd08a3e, roughness: 0.65 }));

    // Simple fishing boats on the harbor water.
    const hullMaterial = new THREE.MeshStandardMaterial({ color: 0xe4ddcb, roughness: 0.72 });
    const trimMaterial = new THREE.MeshStandardMaterial({ color: 0x2f6f7e, roughness: 0.65 });
    for (let i = 0; i < 9; i++) {
      const x = -250 + i * 62 + (i % 3) * 9;
      const z = 365 + (i % 2) * 28;
      const boat = new THREE.Group();
      const hull = new THREE.Mesh(new THREE.BoxGeometry(13, 2.2, 3.8), hullMaterial);
      hull.position.y = 0.8;
      const bow = new THREE.Mesh(new THREE.ConeGeometry(1.9, 5, 4), trimMaterial);
      bow.rotation.z = -Math.PI / 2;
      bow.rotation.y = Math.PI / 4;
      bow.position.set(8.6, 0.8, 0);
      const cabin = new THREE.Mesh(new THREE.BoxGeometry(3.4, 2.6, 3), trimMaterial);
      cabin.position.set(-1, 3, 0);
      const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.09, 0.12, 10, 5), steel);
      mast.position.set(2.8, 6, 0);
      boat.add(hull, bow, cabin, mast);
      boat.position.set(x, -0.2, z);
      boat.rotation.y = (i % 3 - 1) * 0.22;
      boat.traverse((node) => { if (node instanceof THREE.Mesh) node.castShadow = false; });
      this.group.add(boat);
    }
  }

  private buildBridgeDetails(): void {
    const pylons: InstanceSpec[] = [];
    for (let fraction = 0.175; fraction <= 0.245; fraction += 0.014) {
      const sample = sampleAtDistance(TRACK_LENGTH * fraction);
      for (const side of [-1, 1]) {
        const offset = side * 4.9;
        pylons.push({
          x: sample.x + sample.nx * offset,
          y: sample.y - 4.5,
          z: sample.z + sample.nz * offset,
          scale: 1,
          scaleY: 0.72,
          rotation: -sample.heading
        });
      }
    }
    this.addInstanced(
      new THREE.BoxGeometry(2.2, 10, 2.2),
      new THREE.MeshStandardMaterial({ color: 0x8b8d88, roughness: 0.9 }),
      pylons,
      { castShadow: false, regional: false }
    );
  }

  private buildSignsAndGantries(): void {
    const texture = signTexture();
    const signMaterial = new THREE.MeshStandardMaterial({ map: texture, roughness: 0.72, side: THREE.DoubleSide });
    const postMaterial = new THREE.MeshStandardMaterial({ color: 0x4b4f52, roughness: 0.7, metalness: 0.3 });
    const candidates: TrackSample[] = [];
    for (let i = 80; i < TRACK_SAMPLES.length; i += 55) {
      const sample = TRACK_SAMPLES[i];
      if (Math.abs(sample.curvature) > 0.0045) candidates.push(sample);
    }
    for (const sample of candidates.slice(0, 16)) {
      const side = sample.curvature > 0 ? -1 : 1;
      const offset = side * 8.1;
      const x = sample.x + sample.nx * offset;
      const z = sample.z + sample.nz * offset;
      const y = heightOnTrack(sample, offset);
      const board = new THREE.Mesh(new THREE.PlaneGeometry(3.6, 1.8), signMaterial);
      board.position.set(x, y + 1.65, z);
      board.rotation.y = Math.atan2(-sample.tx, -sample.tz);
      if (side < 0) board.rotation.y += Math.PI;
      board.castShadow = false;
      this.group.add(board);
      this.box([0.16, 1.8, 0.16], [x, y + 0.75, z], postMaterial, 0, false);
    }

    const makeGantry = (fraction: number, label: string, color: number) => {
      const sample = sampleAtDistance(TRACK_LENGTH * fraction);
      const material = new THREE.MeshStandardMaterial({ color, roughness: 0.55, metalness: 0.25 });
      for (const side of [-1, 1]) {
        const offset = side * 7.4;
        this.box(
          [0.55, 7.2, 0.55],
          [sample.x + sample.nx * offset, heightOnTrack(sample, offset) + 3.6, sample.z + sample.nz * offset],
          material,
          -sample.heading
        );
      }
      const beam = this.box([0.55, 0.8, 15.4], [sample.x, sample.y + 7.1, sample.z], material, -sample.heading);
      beam.castShadow = true;
      if (label) {
        const banner = new THREE.Mesh(
          new THREE.PlaneGeometry(13.5, 1.7),
          new THREE.MeshStandardMaterial({ map: bannerTexture(), roughness: 0.72, side: THREE.DoubleSide })
        );
        banner.position.set(sample.x - sample.tx * 0.34, sample.y + 6.05, sample.z - sample.tz * 0.34);
        banner.rotation.y = Math.atan2(-sample.tx, -sample.tz);
        this.group.add(banner);
      }
    };
    makeGantry(0, "ARCA SPORT", 0x17333d);
    makeGantry(1 / 3, "", 0xd08a3e);
    makeGantry(2 / 3, "", 0x2f6f7e);
  }

  private buildLighthouse(): THREE.Mesh {
    const sample = sampleAtDistance(TRACK_LENGTH * 0.605);
    const offset = -22;
    const x = sample.x + sample.nx * offset;
    const z = sample.z + sample.nz * offset;
    const y = terrainHeight(x, z);
    const tower = new THREE.Mesh(
      new THREE.CylinderGeometry(2.7, 3.8, 24, 14),
      new THREE.MeshStandardMaterial({ map: lighthouseTexture(), roughness: 0.82 })
    );
    tower.position.set(x, y + 12, z);
    tower.castShadow = true;
    tower.receiveShadow = true;
    this.group.add(tower);
    const gallery = new THREE.Mesh(
      new THREE.CylinderGeometry(3.5, 3.5, 0.7, 14),
      new THREE.MeshStandardMaterial({ color: 0x26343b, roughness: 0.6, metalness: 0.3 })
    );
    gallery.position.set(x, y + 24.3, z);
    gallery.castShadow = true;
    this.group.add(gallery);
    const lamp = new THREE.Mesh(
      new THREE.SphereGeometry(1.45, 12, 8),
      new THREE.MeshStandardMaterial({ color: 0xffd98a, emissive: 0xffb454, emissiveIntensity: 2.4, roughness: 0.3 })
    );
    lamp.position.set(x, y + 26.1, z);
    this.group.add(lamp);
    const cap = new THREE.Mesh(
      new THREE.ConeGeometry(2.6, 2.6, 12),
      new THREE.MeshStandardMaterial({ color: 0x26343b, roughness: 0.65 })
    );
    cap.position.set(x, y + 28.4, z);
    cap.castShadow = true;
    this.group.add(cap);
    const keeper = this.box([9, 4.5, 7], [x + 8, y + 2.25, z + 3], new THREE.MeshStandardMaterial({ color: 0xe2d7c2, roughness: 0.88 }), 0.4);
    keeper.castShadow = true;
    return lamp;
  }

  private buildMountainsAndClouds(): void {
    const mountainMaterial = new THREE.MeshStandardMaterial({ color: 0x7d968d, roughness: 1, flatShading: true, fog: false });
    const volcanoMaterial = new THREE.MeshStandardMaterial({ color: 0x66736d, roughness: 1, flatShading: true, fog: false });
    const volcano = new THREE.Mesh(new THREE.ConeGeometry(330, 250, 11), volcanoMaterial);
    volcano.position.set(-110, 92, -690);
    volcano.rotation.y = 0.35;
    this.group.add(volcano);
    const crater = new THREE.Mesh(new THREE.CylinderGeometry(58, 82, 28, 9), new THREE.MeshStandardMaterial({ color: 0x332f2d, roughness: 1, flatShading: true }));
    crater.position.set(-110, 214, -690);
    this.group.add(crater);
    for (let i = 0; i < 9; i++) {
      const angle = (i / 9) * Math.PI * 2;
      if (Math.sin(angle) > -0.15 && Math.cos(angle) > -0.7) continue;
      const radius = 900 + (i % 3) * 110;
      const mountain = new THREE.Mesh(new THREE.ConeGeometry(190 + (i % 4) * 45, 150 + (i % 3) * 55, 11), mountainMaterial);
      mountain.position.set(Math.cos(angle) * radius, 42, Math.sin(angle) * radius - 80);
      mountain.scale.z = 0.72;
      mountain.rotation.y = angle;
      this.group.add(mountain);
    }

    const cloudMaterial = new THREE.MeshBasicMaterial({
      color: 0xf7f3e8,
      transparent: true,
      opacity: 0.42,
      depthWrite: false,
      fog: false
    });
    const random = mulberry(77123);
    for (let i = 0; i < 22; i++) {
      const cloud = new THREE.Group();
      const puffs = 3 + Math.floor(random() * 3);
      for (let j = 0; j < puffs; j++) {
        const puff = new THREE.Mesh(new THREE.SphereGeometry(18 + random() * 24, 8, 5), cloudMaterial);
        puff.position.set(j * 24 - puffs * 10, random() * 7, random() * 18);
        puff.scale.y = 0.28;
        cloud.add(puff);
      }
      cloud.position.set(-760 + random() * 1520, 265 + random() * 105, -620 + random() * 1050);
      this.cloudGroup.add(cloud);
    }
    this.group.add(this.cloudGroup);
  }

  setQuality(profile: QualityProfile): void {
    this.sun.shadow.mapSize.set(profile.shadowMap, profile.shadowMap);
    if (this.sun.shadow.map) {
      this.sun.shadow.map.dispose();
      this.sun.shadow.map = null;
    }
    const half = profile.shadowDistance * 0.58;
    const camera = this.sun.shadow.camera;
    camera.left = -half;
    camera.right = half;
    camera.top = half;
    camera.bottom = -half;
    camera.updateProjectionMatrix();
    this.roadMaterial.map!.anisotropy = profile.anisotropy;
    for (const entry of this.qualityMeshes) {
      entry.mesh.count = Math.max(1, Math.floor(entry.full * profile.vegetationScale));
    }
  }

  update(time: number, focus: THREE.Vector3): void {
    const snappedX = Math.round(focus.x / 4) * 4;
    const snappedZ = Math.round(focus.z / 4) * 4;
    this.sun.position.set(snappedX - 150, focus.y + 210, snappedZ + 95);
    this.sun.target.position.set(snappedX, focus.y, snappedZ);
    this.sea.position.y = -0.55 + Math.sin(time * 0.55) * 0.045;
    this.cloudGroup.position.x = Math.sin(time * 0.006) * 18;
    const lampMaterial = this.lighthouseLamp.material as THREE.MeshStandardMaterial;
    lampMaterial.emissiveIntensity = 2.1 + Math.sin(time * 1.7) * 0.55;
  }
}
