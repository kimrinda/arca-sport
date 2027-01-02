import * as THREE from "three";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { ShaderPass } from "three/addons/postprocessing/ShaderPass.js";
import { SMAAPass } from "three/addons/postprocessing/SMAAPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import "./style.css";
import { SynthAudio } from "./audio.js";
import { ExhaustFxSystem } from "./render/exhaustFx.js";
import { bindVolumeSliders } from "./volumes.js";
import { AVAILABLE_CAR_SPECS, CAR_SPECS, getCarSpec, isFrozenCarId, migrateCarId, type CarId, type CarSpec } from "./sim/cars.js";
import {
  SIM_STEP,
  cloneCarState,
  createCarState,
  interpolateCar,
  resetCarToStation,
  sampleGroundPose,
  stepCar,
  type CarInput,
  type CarState
} from "./sim/car.js";
import {
  QUALITY_PROFILES,
  RenderGovernor,
  renderScaleForWidth,
  type QualityName
} from "./sim/quality.js";
import {
  DriftTracker,
  GhostRecorder,
  LapTracker,
  encodeInputRecording,
  formatTime,
  sampleGhost,
  type GhostSample
} from "./sim/race.js";
import { TRACK_LENGTH, TRACK_SAMPLES, queryTrack, sampleAtDistance } from "./sim/track.js";
import { CarView, Effects } from "./render/carView.js";
import { World } from "./render/world.js";
import { MouseLookController, chaseLookOffsets } from "./render/mouseLook.js";
import {
  TireEffectsSystem, createWheelSamples, fillWheelSamples, SURFACE_GRAMMAR
} from "./render/tireEffects.js";
import { setAuthoredStartupRenderer } from "./render/authoredAssets.js";
import { setTextureStartupRenderer } from "./render/textures.js";
import { precompileStaged, startupScheduler } from "./render/startupScheduler.js";
import { LoadingGate } from "./loadingState.js";

const VERSION = "0.20.0";
const params = new URLSearchParams(window.location.search);
const driveIntent = (window as unknown as {
  __arcaIntent?: { car: string; color: number; mode: string; sector: number; quality: string };
}).__arcaIntent;
if (params.get("shot") === "1") document.body.classList.add("shot-mode");
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

const canvas = $("game") as HTMLCanvasElement;
const hud = $("hud");
const menu = $("menu");
const pausePanel = $("pause");
const resultsPanel = $("results");
const touchControls = $("touch-controls");
const qualitySelect = $("quality-select") as HTMLSelectElement;
const pauseQualitySelect = $("pause-quality-select") as HTMLSelectElement;
const postSelect = $("post-select") as HTMLSelectElement;
const reflectionSelect = $("reflection-select") as HTMLSelectElement;
const grassSelect = $("grass-select") as HTMLSelectElement;
const frameCapSelect = $("frame-cap-select") as HTMLSelectElement;
const desktopSettings = {
  post: localStorage.getItem("arca-sport-post") === "off" ? "off" : "auto",
  reflections: localStorage.getItem("arca-sport-reflections") === "off" ? "off" : "auto",
  grass: Number(localStorage.getItem("arca-sport-grass") ?? "1") || 1,
  // A browser game with no frame cap will happily burn a discrete
  // GPU at display refresh long past the point the extra frames
  // read in a drift. 60 FPS is the desktop default; the pause menu
  // can raise it or uncap it. The stored value must be parsed from
  // the raw string: Number(null) is 0, which is also the uncapped
  // value, so the old parse silently defaulted every fresh player
  // to uncapped at full display refresh. That was a large part of
  // the 62 percent GPU reading on an RTX 4060.
  frameCap: (() => {
    const raw = localStorage.getItem("arca-sport-frame-cap");
    const value = raw === null ? NaN : Number(raw);
    return [60, 90, 120, 0].includes(value) ? value : 60;
  })()
};
postSelect.value = desktopSettings.post;
reflectionSelect.value = desktopSettings.reflections;
grassSelect.value = String(desktopSettings.grass);
frameCapSelect.value = String(desktopSettings.frameCap);
const perfPanel = $("perf");
const centerMessage = $("center-message");
const driftPopup = $("drift-popup");
const toast = $("toast");

type RunMode = "time" | "drift" | "free" | "practice";
type AppMode = "menu" | "playing" | "paused" | "results";
const RUN_MODE_LABEL: Record<RunMode, string> = {
  time: "TIME ATTACK",
  drift: "DRIFT SCORE",
  free: "FREE RUN",
  practice: "PRACTICE"
};

interface LocalRecord {
  mode: RunMode;
  lapTime: number;
  driftScore: number;
  topSpeedKmh: number;
  date: string;
}
interface CarRecords {
  bestLap: number | null;
  bestDrift: number;
  ghost: GhostSample[];
  records: LocalRecord[];
}
type RecordsBook = Partial<Record<CarId, CarRecords>>;

function loadRecords(): RecordsBook {
  try {
    const raw = localStorage.getItem("arca-sport-alpha-records");
    if (raw) {
      const book = JSON.parse(raw) as Record<string, CarRecords>;
      // Phase 6 roster migration: legacy records move to replacements.
      const legacy: Array<[string, CarId]> = [["alpen-rs", "mistral-w16"], ["vulcano-v10", "toro-v12"]];
      for (const [oldId, newId] of legacy) {
        const old = book[oldId];
        if (!old) continue;
        const current = book[newId];
        if (!current) book[newId] = old;
        else {
          if (old.bestLap && (!current.bestLap || old.bestLap < current.bestLap)) {
            current.bestLap = old.bestLap; current.ghost = old.ghost;
          }
          current.bestDrift = Math.max(current.bestDrift, old.bestDrift);
          current.records = [...current.records, ...old.records];
        }
        delete book[oldId];
      }
      return book as RecordsBook;
    }
  } catch { /* fresh book below */ }
  const book: RecordsBook = {};
  const oldBest = Number(localStorage.getItem("arca-sport-best-lap"));
  if (Number.isFinite(oldBest) && oldBest > 20) {
    let ghost: GhostSample[] = [];
    try { ghost = JSON.parse(localStorage.getItem("arca-sport-best-ghost") ?? "[]") as GhostSample[]; } catch { ghost = []; }
    book["kaze-gt"] = { bestLap: oldBest, bestDrift: 0, ghost, records: [] };
  }
  return book;
}
const recordsBook = loadRecords();
function recordsFor(id: CarId): CarRecords {
  if (!recordsBook[id]) recordsBook[id] = { bestLap: null, bestDrift: 0, ghost: [], records: [] };
  return recordsBook[id] as CarRecords;
}
function saveRecords(): void {
  try { localStorage.setItem("arca-sport-alpha-records", JSON.stringify(recordsBook)); } catch { /* storage full */ }
}

function storedQuality(): QualityName {
  const fromIntent = driveIntent?.quality;
  if (fromIntent === "low" || fromIntent === "medium" || fromIntent === "high" || fromIntent === "ultra") return fromIntent;
  const fromUrl = params.get("quality");
  if (fromUrl === "low" || fromUrl === "medium" || fromUrl === "high" || fromUrl === "ultra") return fromUrl;
  const stored = localStorage.getItem("arca-sport-quality");
  if (stored === "low" || stored === "medium" || stored === "high" || stored === "ultra") return stored;
  return window.matchMedia("(pointer: coarse)").matches ? "low" : "high";
}

let quality: QualityName = storedQuality();
qualitySelect.value = quality;
pauseQualitySelect.value = quality;

const renderer = new THREE.WebGLRenderer({
  canvas,
  // The composer renders the scene into its own target; MSAA on
  // the default framebuffer only antialiases the final fullscreen
  // quad and still costs a multisampled backbuffer resolve.
  antialias: false,
  alpha: false,
  powerPreference: "high-performance",
  stencil: false
});
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
// Exposure 1.08 with environment intensity below: the marriage
// pass moved aerial depth into fog and the flank read into the
// hero environment, so exposure no longer has to lift shade sides
// at the cost of washing sky and plaster highlights over.
renderer.toneMappingExposure = 1.04;
renderer.shadowMap.enabled = true;
// PCFSoft was removed from Three; PCF plus shadow radius is the soft
// path that exists in this version, set on the sun in world.ts.
renderer.shadowMap.type = THREE.PCFShadowMap;
renderer.shadowMap.autoUpdate = false;
renderer.shadowMap.needsUpdate = true;
setAuthoredStartupRenderer(renderer);
setTextureStartupRenderer(renderer);
startupScheduler.setBudgetMs(10);

const scene = new THREE.Scene();
// Matches the aerial fog color so any pixel the sky dome does not
// cover still reads as haze, never a different blue.
scene.background = new THREE.Color(0x8fb0c2);
const camera = new THREE.PerspectiveCamera(62, 1, 0.08, 3200);
const worldStart = performance.now();
const world = new World(QUALITY_PROFILES[quality]);
if (params.get("timing") === "1") console.info(`[arca-timing] world total ${Math.round(performance.now() - worldStart)}ms`);
scene.fog = world.fog ?? (world.group.userData.fog as THREE.FogExp2);
if (world.environmentTexture) {
  scene.environment = world.environmentTexture;
  // IBL supports the directional sun, it does not compete with it.
  // Baseline canvas env at 0.60, photographic HDRI at 0.64 below:
  // shade sides lift toward the sun side without the sky washing,
  // and the sun stays the modelling light.
  scene.environmentIntensity = 0.56;
}
scene.add(world.group);
window.addEventListener("arca-sky-hdri", (event) => {
  if (params.get("sky") === "0") return;
  const detail = (event as CustomEvent<{ texture: THREE.Texture; sunU?: number }>).detail;
  const texture = detail.texture;
  const skyOffset = world.setSkyTexture(texture, detail.sunU);
  if (params.get("sky") === "bg") return;
  const pmrem = new THREE.PMREMGenerator(renderer);
  const env = pmrem.fromEquirectangular(texture).texture;
  scene.environment = env;
  scene.environmentIntensity = 0.58;
  // Same azimuth rotation as the sky dome, so IBL sun highlights and
  // cast shadows agree on where the sun is.
  scene.environmentRotation.y = skyOffset * Math.PI * 2;
  pmrem.dispose();
});

// Staggered reflection probe, Ultra only (reflectionTier 2):
// one 192 px cube face every second frame, a fresh cycle only
// after 180 m or 20 s, and never while smoke, speed or frame
// time say the frame is already spent. High and below keep
// the pre-baked 1K HDRI PMREM environment with no scene
// re-render at all. The car is hidden during capture so paint and glass
// reflect the circuit instead of themselves. Rendering all six faces in
// one frame stalls software rendering and spikes real GPUs, so never do it.
const reflectionTarget = new THREE.WebGLCubeRenderTarget(256, {
  type: THREE.HalfFloatType,
  generateMipmaps: true,
  minFilter: THREE.LinearMipmapLinearFilter
});
const reflectionFaces: THREE.PerspectiveCamera[] = [];
{
  const orientations: Array<[THREE.Vector3, THREE.Vector3]> = [
    [new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 1, 0)],
    [new THREE.Vector3(-1, 0, 0), new THREE.Vector3(0, 1, 0)],
    [new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 1)],
    [new THREE.Vector3(0, -1, 0), new THREE.Vector3(0, 0, -1)],
    [new THREE.Vector3(0, 0, 1), new THREE.Vector3(0, 1, 0)],
    [new THREE.Vector3(0, 0, -1), new THREE.Vector3(0, 1, 0)]
  ];
  for (const [look, up] of orientations) {
    const faceCamera = new THREE.PerspectiveCamera(90, 1, 0.4, 1200);
    faceCamera.up.copy(up);
    faceCamera.lookAt(look);
    reflectionFaces.push(faceCamera);
  }
}
let reflectionSize = 256;
let reflectionFace = 0;
let reflectionCenter = new THREE.Vector3(1e9, 0, 1e9);
let reflectionCycleStart = -10;
let reflectionFrameParity = 0;
let lastFrameMs = 16.7;
function applyReflectionTexture(): void {
  const texture = reflectionTarget.texture;
  carView.group.traverse((node) => {
    if (!(node instanceof THREE.Mesh)) return;
    const materials = Array.isArray(node.material) ? node.material : [node.material];
    for (const material of materials) {
      if (!(material instanceof THREE.MeshStandardMaterial ||
            material instanceof THREE.MeshPhysicalMaterial)) continue;
      // Only reflective surfaces take the probe: paint, glass, carbon,
      // rims and lamp lenses. Interior, fabric, rubber and screens keep
      // the scene environment at their low authored intensity, so the
      // cockpit dash does not pick up a bright sky cube and wash out.
      // The ghost material is transparent without a lens name; skip it.
      const reflective = material.envMapIntensity >= 0.4 ||
        (material instanceof THREE.MeshPhysicalMaterial && material.clearcoat > 0.3);
      const ghostLike = material.transparent && material.opacity < 0.4 &&
        !/glass|lens/i.test(material.name);
      if (!reflective || ghostLike) continue;
      if (material.envMap !== texture) {
        material.envMap = texture;
        material.needsUpdate = true;
      }
    }
  });
  world.setReflectionTexture(texture);
}
function updateReflectionProbe(nowSeconds: number): void {
  if (params.get("shot") === "1" && params.get("refl") !== "1") return;
  // Never spend a scene render on the probe while frames are already
  // long: that was part of the drive away hang spiral.
  if (renderMs > 14 || lastFrameMs > 17.4 || governor.scale < 1) return;
  if (tireFx.stats.smokeParticles > 80) return;
  if (Math.hypot(renderCar.forwardSpeed, renderCar.sideSpeed) > 20) return;
  // One cube face every second frame. A full scene render per
  // frame for six frames, repeating every 16 m, was a second
  // scene submission hiding inside the drift frame.
  reflectionFrameParity ^= 1;
  if (reflectionFrameParity === 0) return;
  const tier = QUALITY_PROFILES[quality].reflectionTier;
  if (tier < 2 || desktopSettings.reflections === "off" || params.get("refl") === "0") return;
  if (reflectionFace >= 6) {
    const moved = Math.hypot(renderCar.x - reflectionCenter.x, renderCar.z - reflectionCenter.z);
    // 180 m or 20 s between cycles: paint reflection is a
    // refinement on top of the HDRI environment, not a
    // per-sector cost hiding inside the drift frame.
    if (moved < 180 && nowSeconds - reflectionCycleStart < 20) return;
    reflectionFace = 0;
  }
  const wantedSize = tier >= 3 ? 256 : 192;
  if (wantedSize !== reflectionSize) {
    reflectionSize = wantedSize;
    reflectionTarget.setSize(wantedSize, wantedSize);
  }
  if (reflectionFace === 0) {
    // Beltline height, so the horizon in the cube lands mid panel on
    // the paint instead of high on the glasshouse.
    reflectionCenter.set(renderCar.x, renderCar.y + 0.95, renderCar.z);
    reflectionCycleStart = nowSeconds;
  }
  const faceCamera = reflectionFaces[reflectionFace];
  faceCamera.position.copy(reflectionCenter);
  const carWasVisible = carView.group.visible;
  const shadowWasVisible = carView.blobShadow.visible;
  const ghostWasVisible = ghostView.group.visible;
  carView.group.visible = false;
  carView.blobShadow.visible = false;
  ghostView.group.visible = false;
  const shadowAutoUpdate = renderer.shadowMap.autoUpdate;
  renderer.shadowMap.autoUpdate = false;
  renderer.setRenderTarget(reflectionTarget, reflectionFace);
  renderer.render(scene, faceCamera);
  renderer.setRenderTarget(null);
  renderer.shadowMap.autoUpdate = shadowAutoUpdate;
  carView.group.visible = carWasVisible;
  carView.blobShadow.visible = shadowWasVisible;
  ghostView.group.visible = ghostWasVisible;
  reflectionFace++;
  if (reflectionFace >= 6) {
    applyReflectionTexture();
    // Capture proof hook: parent frames with refl=1 can verify the
    // probe actually applied to paint, glass and water instead of
    // assuming it from code. Count of completed cycles.
    const cycles = Number(document.body.dataset.arcaReflectionCycles ?? 0) + 1;
    document.body.dataset.arcaReflectionCycles = String(cycles);
    document.body.dataset.arcaReflectionProbe = "applied";
  }
}

function composerSamples(name: QualityName): number {
  // One antialiasing path per tier, never MSAA plus SMAA
  // stacked: Medium 0 samples plus SMAA, High 2x MSAA (which
  // also feeds alpha to coverage on authored foliage) with
  // no SMAA, Ultra 4x MSAA with no SMAA. 4x MSAA on a half
  // float composer target at 1920 wide was a large fixed GPU
  // cost before any scene work on the default tier.
  return name === "ultra" ? 4 : name === "high" ? 2 : 0;
}
let composerSampleCount = composerSamples(quality);
const renderTarget = new THREE.WebGLRenderTarget(window.innerWidth, window.innerHeight, {
  type: THREE.HalfFloatType,
  samples: composerSampleCount
});
const composer = new EffectComposer(renderer, renderTarget);
composer.addPass(new RenderPass(scene, camera));
const bloomPass = new UnrealBloomPass(new THREE.Vector2(Math.max(1, window.innerWidth >> 1), Math.max(1, window.innerHeight >> 1)), 0.18, 0.35, 1.15);
composer.addPass(bloomPass);
// Single tap grade: saturation, contrast, cool shadow lift,
// warm highlight and vignette in one fullscreen pass. No
// chromatic aberration, sharpen taps or animated grain; each
// of those paid extra texture reads per pixel for a look the
// daylight grade does not need.
const gradePass = new ShaderPass({
  uniforms: {
    tDiffuse: { value: null },
    uStrength: { value: 1 }
  },
  vertexShader: `varying vec2 vUv; void main(){ vUv=uv; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0); }`,
  fragmentShader: `
    uniform sampler2D tDiffuse; uniform float uStrength;
    varying vec2 vUv;
    void main(){
      vec3 color = texture2D(tDiffuse, vUv).rgb;
      float luma = dot(color, vec3(0.2126,0.7152,0.0722));
      color = mix(vec3(luma), color, mix(1.0, 1.07, uStrength));
      color = (color - 0.5) * mix(1.0, 1.07, uStrength) + 0.5;
      color += vec3(0.010,0.013,0.016) * (1.0 - smoothstep(0.0,0.5,luma)) * uStrength;
      color += vec3(0.016,0.006,-0.010) * smoothstep(0.45,1.0,luma) * uStrength;
      float dist = length(vUv - 0.5);
      float vignette = smoothstep(0.92,0.38,dist);
      color *= mix(0.92,1.0,vignette);
      gl_FragColor = vec4(max(color, vec3(0.0)), 1.0);
    }`
});
composer.addPass(gradePass);
const smaaPass = new SMAAPass();
composer.addPass(smaaPass);
composer.addPass(new OutputPass());
let postEnabled = true;
function configurePost(): void {
  const wantedSamples = composerSamples(quality);
  if (wantedSamples !== composerSampleCount) {
    composerSampleCount = wantedSamples;
    const width = Math.max(1, composer.renderTarget1.width);
    const height = Math.max(1, composer.renderTarget1.height);
    const oldTarget1 = composer.renderTarget1;
    const oldTarget2 = composer.renderTarget2;
    composer.reset(new THREE.WebGLRenderTarget(width, height, {
      type: THREE.HalfFloatType,
      samples: wantedSamples
    }));
    // reset() swaps in fresh targets without freeing the old pair;
    // dispose them so repeated quality switches do not leak GPU memory.
    oldTarget1.dispose();
    if (oldTarget2 !== oldTarget1) oldTarget2.dispose();
    resize();
  }
  const tier = QUALITY_PROFILES[quality].postTier;
  postEnabled = tier > 0 && params.get("post") !== "0" && desktopSettings.post !== "off";
  bloomPass.enabled = tier >= 3;
  // Threshold up and strength down: DRL blades, projector lenses and
  // bright sky were blooming into targets in daylight frames.
  bloomPass.strength = 0.18;
  bloomPass.threshold = 1.15;
  bloomPass.radius = 0.35;
  gradePass.enabled = tier >= 1;
  gradePass.uniforms.uStrength.value = tier >= 3 ? 0.95 : tier === 2 ? 0.85 : 0.5;
  // SMAA only on Medium, the one tier whose composer target
  // has 0 samples. High and Ultra resolve through MSAA, so
  // stacking SMAA there only softens the car and markings
  // while paying a second full screen pass.
  smaaPass.enabled = tier === 1;
  document.body.classList.toggle("post-low", tier === 0);
}


const loadingPanel = $("loading");
const loadingBar = $("loading-bar");
const loadingLabel = $("loading-label");
const loadingReadyButton = $("loading-ready") as HTMLButtonElement;
const loadingRetryButton = $("loading-retry") as HTMLButtonElement;
let loadingDone = false;
let texturePct = 0;
let texturesReadyAt = 0;
const loadingStartedAt = performance.now();
const loadingGate = new LoadingGate({ stallMs: 45000, startedAt: loadingStartedAt });
let loadingTimer = 0;
// Real transferred bytes so far, from resource timing. Same origin
// static hosting reports transferSize; cached entries report near
// zero, which is the honest repeat visit number.
function transferBytesSoFar(): number {
  let total = 0;
  for (const entry of performance.getEntriesByType("resource")) {
    total += (entry as PerformanceResourceTiming).transferSize || 0;
  }
  return total;
}
// Ready and Retry handlers attach exactly once, before any snapshot
// can fire the transition, so the ready state always has a working
// action. The ready click is the user gesture pointer lock needs.
loadingReadyButton.addEventListener("click", () => {
  if (!loadingGate.acceptReady()) return;
  loadingReadyButton.disabled = true;
  loadingPanel.classList.add("hidden");
  loadingPanel.setAttribute("aria-hidden", "true");
  document.body.dataset.arcaLoadingPhase = "driving";
  void startGame();
});
loadingRetryButton.addEventListener("click", () => {
  loadingRetryButton.disabled = true;
  window.location.reload();
});
// The loading card is plain DOM with extracted CSS, so it paints before
// this module runs and stays up through the synchronous world build.
// Textures own the first 70 percent of the bar, authored placement
// waves (published on body dataset by world.ts) own the rest. The
// gate in loadingState.ts decides ready: textures done, authored
// placement final after wave 3, selected hero car present. Wave 4 is
// variant refinement and keeps streaming behind the driving budget;
// waiting on it, or on an authored model only one car has, was the
// static full bar with a Circuit ready label and no way in.
// Startup timeline in one dataset object for capture proof:
// world build, critical textures, ready gate, first frame
// and transferred bytes at each mark. Individual dataset
// fields stay for existing tooling; this is the split a
// cold startup claim has to quote.
function publishStartupTimeline(stage: string): void {
  const data = document.body.dataset;
  data.arcaStartupTimeline = JSON.stringify({
    stage,
    worldMs: Number(data.arcaWorldMs ?? 0),
    texturesReadyMs: Number(data.arcaTexturesReadyMs ?? 0),
    readyMs: Number(data.arcaReadyMs ?? 0),
    firstFrameMs: Number(data.arcaFirstFrameMs ?? 0),
    transferBytesAtLift: Number(data.arcaTransferBytesAtLift ?? 0),
    transferBytesAtAuthoredFinal:
      Number(data.arcaTransferBytesAtAuthoredFinal ?? 0),
    transferBytesNow: transferBytesSoFar(),
    authoredFinal: data.arcaAuthoredFinal === "1",
    streamPending: data.arcaLoadingStreamPending === "1",
    quality
  });
}
function refreshLoading(): void {
  if (loadingDone) return;
  const state = loadingGate.update({
    texturePct,
    placed: Number(document.body.dataset.arcaAuthoredAssets ?? 0),
    total: Number(document.body.dataset.arcaAuthoredTotal ?? 0),
    authoredFinal: document.body.dataset.arcaAuthoredFinal === "1",
    heroReady: document.body.dataset.arcaHeroCarReady === "1" ||
      Boolean(document.body.dataset.arcaAuthoredKaze)
  }, performance.now());
  loadingBar.style.width = `${state.pct}%`;
  loadingLabel.textContent = state.label;
  document.body.dataset.arcaLoadingPhase = state.phase;
  document.body.dataset.arcaLoadingPct = String(state.pct);
  // Retry only for a genuine no progress stall. Progress resuming or
  // ready landing withdraws it; a timeout never overwrites ready.
  loadingRetryButton.classList.toggle("hidden", !state.retryVisible);
  document.body.dataset.arcaLoadingFallback = state.retryVisible ? "1" : "0";
  if (!state.done) return;
  loadingDone = true;
  window.clearInterval(loadingTimer);
  startupScheduler.setBudgetMs(2.5);
  void precompileStaged(renderer, scene, camera,
    { batchSize: 6, label: "shader-precompile-menu" });
  document.body.dataset.arcaTexturesReady = "1";
  document.body.dataset.arcaLoadingLiftMs =
    String(Math.round(performance.now() - loadingStartedAt));
  document.body.dataset.arcaLoadingStreamPending =
    document.body.dataset.arcaAuthoredWave4Done === "1" ? "0" : "1";
  document.body.dataset.arcaTransferBytesAtLift =
    String(transferBytesSoFar());
  document.body.dataset.arcaReadyMs =
    String(Math.round(performance.now() - loadingStartedAt));
  publishStartupTimeline("ready");
  if (driveIntent && !params.get("view")) {
    loadingReadyButton.disabled = false;
    loadingReadyButton.classList.remove("hidden");
    loadingReadyButton.focus();
  } else if (params.get("view") !== "loading") {
    window.setTimeout(() => {
      loadingPanel.classList.add("hidden");
      loadingPanel.setAttribute("aria-hidden", "true");
    }, params.get("view") ? 0 : 420);
  }
}
function setLoadingProgress(done: number, total: number, label = "circuit textures"): void {
  void label;
  // Monotonic: several texture series report their own done and total,
  // so a later series can report a lower percentage than an earlier
  // finished one. The bar and the ready latch must never go backwards,
  // or loadingDone can stay false forever in shot mode.
  const reported = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 100;
  texturePct = Math.max(texturePct, reported);
  if (texturePct >= 100 && texturesReadyAt === 0) {
    texturesReadyAt = performance.now();
    document.body.dataset.arcaTexturesReadyMs =
      String(Math.round(texturesReadyAt - loadingStartedAt));
  }
  refreshLoading();
}
window.addEventListener("arca-texture-progress", (event) => {
  const detail = (event as CustomEvent<{ done: number; total: number; label?: string }>).detail;
  if (detail) setLoadingProgress(detail.done, detail.total, detail.label);
});
loadingTimer = window.setInterval(refreshLoading, 250);
// Record transferred bytes once authored placement is final, so first
// load proof can split menu usable bytes from full stream bytes.
const authoredFinalTimer = window.setInterval(() => {
  if (document.body.dataset.arcaAuthoredFinal === "1") {
    document.body.dataset.arcaTransferBytesAtAuthoredFinal =
      String(transferBytesSoFar());
    publishStartupTimeline("authored-final");
    window.clearInterval(authoredFinalTimer);
  }
}, 500);

let selectedSpec: CarSpec = getCarSpec(migrateCarId(driveIntent?.car ?? params.get("car") ?? localStorage.getItem("arca-sport-car")));
const storedColor = localStorage.getItem(`arca-sport-color-${selectedSpec.id}`);
let colorIndex = Math.max(0, Math.min(selectedSpec.colors.length - 1,
  Number(driveIntent?.color ?? params.get("color") ?? storedColor ?? (selectedSpec.id === "kaze-gt" ? 1 : 0)) || 0));
let runMode: RunMode = (["time", "drift", "free", "practice"].includes(driveIntent?.mode ?? params.get("mode") ?? "")
  ? (driveIntent?.mode ?? params.get("mode")) as RunMode : "time");
let practiceSector = Math.max(0, Math.min(2, Number(driveIntent?.sector ?? params.get("sector") ?? 0) || 0));

const carView = new CarView(selectedSpec, selectedSpec.colors[colorIndex].hex, false);
const ghostView = new CarView(selectedSpec, 0x9fd8e8, true);
scene.add(carView.group, carView.blobShadow, ghostView.group, ghostView.blobShadow);
const effects = new Effects();
scene.add(effects.group);
const tireFx = new TireEffectsSystem(scene, quality);
const tireHeightAt = (x: number, z: number): number =>
  queryTrack(x, z, car.stationIndex).height;
// Exhaust node positions are GLB space. The authored model is shifted
// so the hub midpoint lands on the physics centre of gravity, so the
// flame roots take the same x shift as the visual tips.
function exhaustTips(): { x: number; y: number; z: number }[] {
  const shift = (selectedSpec.frontAxle - selectedSpec.rearAxle) / 2;
  return selectedSpec.exhaustNodes.map((node) => ({
    x: node.position[0] + shift,
    y: node.position[1],
    z: node.position[2]
  }));
}
let exhaustFx = new ExhaustFxSystem(carView.group, {
  tips: exhaustTips(),
  tune: selectedSpec.exhaustFlame
});
function rebuildExhaustFx(): void {
  exhaustFx.dispose();
  exhaustFx = new ExhaustFxSystem(carView.group, {
    tips: exhaustTips(),
    tune: selectedSpec.exhaustFlame
  });
  }
const wheelSamples = createWheelSamples();
let splatterTimer = 0;
const paintBase = new Map<string, { color: THREE.Color; roughness: number }>();
function applySplatter(): void {
  const amount = tireFx.stats.splatter;
  carView.group.traverse((node) => {
    if (!(node instanceof THREE.Mesh)) return;
    const materials = Array.isArray(node.material) ? node.material : [node.material];
    for (const material of materials) {
      if (!(material instanceof THREE.MeshPhysicalMaterial)) continue;
      if (!material.name.toLowerCase().includes("paint")) continue;
      let base = paintBase.get(material.uuid);
      if (!base || amount < 0.01) {
        base = { color: material.color.clone(), roughness: material.roughness };
        paintBase.set(material.uuid, base);
      }
      const splat = tireFx.splatterState;
      material.color.copy(base.color).lerp(
        new THREE.Color(splat.tintR, splat.tintG, splat.tintB), splat.paintMix);
      material.roughness = Math.min(0.85, base.roughness + splat.roughnessAdd);
    }
  });
}

let car = createCarState(selectedSpec);
let previousCar = cloneCarState(car);
let renderCar = cloneCarState(car);
const audio = new SynthAudio();
audio.setCar(selectedSpec);
audio.muted = localStorage.getItem("arca-sport-muted") === "1";
audio.setVolumes(bindVolumeSliders((volumes) => audio.setVolumes(volumes)));

const lapTracker = new LapTracker(recordsFor(selectedSpec.id).bestLap);
const driftTracker = new DriftTracker();
const ghostRecorder = new GhostRecorder();
let inputFrames: CarInput[] = [];

let mode: AppMode = "menu";
let cameraMode = params.get("view") === "cockpit" ||
  params.get("view") === "passcockpit" ? 3 : 0;
const CAMERA_NAMES = ["Chase camera", "Far chase camera", "Hood camera", "Cockpit camera", "Bumper camera"];
const CAMERA_VIEWS = ["exterior", "exterior", "hood", "cockpit", "bumper"] as const;
let accumulator = 0;
let elapsed = 0;
let toastTimer = 0;
let centerTimer = 0;
let popupTimer = 0;
let contactCooldown = 0;
let shake = 0;
let hudTimer = 0;
let minimapTimer = 0;
let simMs = 0;
let renderMs = 0;
let overlay = params.get("overlay") === "1";
const governor = new RenderGovernor();
const frameTimes: number[] = [];

const runStats = {
  topSpeedKmh: 0,
  offroadSeconds: 0,
  contacts: 0,
  driftAtLapStart: 0,
  sectorSplits: [] as number[],
  lastSector: 1
};

const keys = new Set<string>();
const touch = { left: false, right: false, throttle: false, brake: false, handbrake: false, nitro: false };
let keyboardSteer = 0;
const isTouchDevice = params.get("touch") === "1" || window.matchMedia("(pointer: coarse)").matches;
document.body.classList.toggle("touch", isTouchDevice);

const garageOrbit = {
  angle: Number(params.get("angle") ?? 0.74) || 0.74,
  // Lower and closer than the old staging: the car is the subject,
  // the road plane in front of it was taking the bottom third of
  // the garage frame and the flank read small against the trees.
  pitch: THREE.MathUtils.clamp(Number(params.get("pitch") ?? 0.085) || 0.085, 0.04, 0.85),
  distance: THREE.MathUtils.clamp(Number(params.get("distance") ?? 5.55) || 5.55, 4.8, 12),
  dragging: false, lastX: 0, lastY: 0, idle: 0
};

const mouseLook = new MouseLookController({
  element: canvas,
  onPauseRequest: () => pauseGame(),
  onFallback: () => showToast("Pointer lock unavailable. Drag to look around.", 2.5)
});
mouseLook.attach();
mouseLook.bindSettingsUI();
// Staging look for captures: ?look=yawRad,pitchRad poses the chase
// orbit without a pointer lock gesture. Shot mode only in practice.
{
  const lookParam = params.get("look");
  if (lookParam) {
    const [yaw, pitch] = lookParam.split(",").map(Number);
    mouseLook.setDriving(true);
    mouseLook.look.targetYaw = Number.isFinite(yaw) ? yaw : 0;
    mouseLook.look.targetPitch = Number.isFinite(pitch) ? pitch : 0;
    mouseLook.look.yaw = mouseLook.look.targetYaw;
    mouseLook.look.pitch = mouseLook.look.targetPitch;
    mouseLook.look.idleSeconds = 0;
  }
}
function lockForDrive(): void {
  mouseLook.setDriving(true);
  void mouseLook.requestLock();
}

function applyQuality(next: QualityName, persist = true): void {
  quality = next;
  qualitySelect.value = next;
  pauseQualitySelect.value = next;
  if (persist) localStorage.setItem("arca-sport-quality", next);
  const profile = { ...QUALITY_PROFILES[next], grassScale: QUALITY_PROFILES[next].grassScale * desktopSettings.grass };
  world.setQuality(profile);
  carView.setDetailLevel(next === "ultra" ? -1 : next === "high" ? 0 : next === "medium" ? 1 : 2);
  ghostView.setDetailLevel(2);
  effects.setParticleScale(profile.particleScale);
  tireFx.setQuality(next);
  configurePost();
  governor.reset();
  resize();
}

function resize(): void {
  const width = Math.max(320, window.innerWidth);
  const height = Math.max(240, window.innerHeight);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
  const scale = renderScaleForWidth(width, window.devicePixelRatio || 1, QUALITY_PROFILES[quality], governor.scale);
  renderer.setPixelRatio(scale);
  renderer.setSize(width, height, false);
  composer.setPixelRatio(scale);
  composer.setSize(width, height);
}
window.addEventListener("resize", resize);
window.addEventListener("orientationchange", () => window.setTimeout(resize, 80));

function showToast(message: string, seconds = 2.4): void {
  toast.textContent = message;
  toast.classList.remove("hidden");
  toastTimer = seconds;
}
function showCenter(message: string, seconds = 1.6): void {
  centerMessage.textContent = message;
  centerMessage.classList.remove("hidden");
  centerTimer = seconds;
}
function showDriftPopup(message: string): void {
  driftPopup.textContent = message;
  driftPopup.classList.remove("hidden");
  popupTimer = 1.15;
}

/* Garage UI */
const carCards = $("car-cards");
const colorRow = $("color-row");
const statGrid = $("stat-grid");

function statBar(label: string, valueText: string, fraction: number): string {
  const pct = Math.max(3, Math.min(100, fraction * 100));
  return `<div class="stat"><div class="stat-head"><span>${label}</span><b>${valueText}</b></div>` +
    `<div class="stat-track"><div class="stat-fill" style="width:${pct.toFixed(0)}%"></div></div></div>`;
}

function refreshGarage(): void {
  const spec = selectedSpec;
  $("car-class").textContent = spec.classLabel;
  $("car-name").textContent = spec.name;
  $("car-engine").textContent = `${spec.engineLabel} · ${spec.drivetrainLabel} · ${spec.weightKg.toLocaleString("en-US")} kg`;
  carCards.innerHTML = CAR_SPECS.map((entry) => isFrozenCarId(entry.id)
    ? `<button type="button" class="car-card frozen" disabled aria-disabled="true">` +
      `<b>${entry.name}</b><span>Coming later</span></button>`
    : `<button type="button" class="car-card${entry.id === spec.id ? " active" : ""}" data-car="${entry.id}" role="tab" aria-selected="${entry.id === spec.id}">` +
      `<b>${entry.name}</b><span>AWD · ${entry.powerHp} hp</span></button>`
  ).join("");
  for (const button of carCards.querySelectorAll<HTMLButtonElement>("[data-car]")) {
    button.addEventListener("click", () => selectCar(button.dataset.car as CarId));
  }
  colorRow.innerHTML = `<span class="color-label">PAINT</span>` + spec.colors.map((color, index) =>
    `<button type="button" class="swatch${index === colorIndex ? " active" : ""}" data-color="${index}" ` +
    `title="${color.name}" aria-label="${color.name}" style="background:#${color.hex.toString(16).padStart(6, "0")}"></button>`
  ).join("");
  for (const button of colorRow.querySelectorAll<HTMLButtonElement>("[data-color]")) {
    button.addEventListener("click", () => selectColor(Number(button.dataset.color)));
  }
  statGrid.innerHTML =
    statBar("Power", `${spec.powerHp} hp`, spec.powerHp / 700) +
    statBar("Torque", `${spec.torqueNm} Nm`, spec.torqueNm / 800) +
    statBar("Top speed", `${spec.topSpeedKmh} km/h`, spec.topSpeedKmh / 340) +
    statBar("Weight", `${spec.weightKg.toLocaleString("en-US")} kg`, 1 - (spec.weightKg - 1250) / 750) +
    statBar("Handling", `${Math.round(spec.handling * 10)}`, spec.handling / 10) +
    statBar("Drift", `${Math.round(spec.drift * 10)}`, spec.drift / 10);
  for (const button of document.querySelectorAll<HTMLButtonElement>("#mode-row [data-mode]")) {
    button.classList.toggle("active", button.dataset.mode === runMode);
  }
  $("sector-row").classList.toggle("hidden", runMode !== "practice");
  for (const button of document.querySelectorAll<HTMLButtonElement>("#sector-row [data-sector]")) {
    button.classList.toggle("active", Number(button.dataset.sector) === practiceSector);
  }
  const records = recordsFor(spec.id);
  $("garage-best").textContent = records.bestLap
    ? `Best lap ${formatTime(records.bestLap)} · Best drift ${Math.round(records.bestDrift).toLocaleString("en-US")}`
    : "No local record yet for this car. Set one.";
  $("hud-car").textContent = spec.name.toUpperCase();
  $("hud-mode").textContent = RUN_MODE_LABEL[runMode];
  $("mute-button").textContent = audio.muted ? "Sound off" : "Sound on";
}

function selectCar(id: CarId): void {
  id = migrateCarId(id);
  selectedSpec = getCarSpec(id);
  localStorage.setItem("arca-sport-car", id);
  colorIndex = Math.max(0, Math.min(selectedSpec.colors.length - 1,
    Number(localStorage.getItem(`arca-sport-color-${id}`) ?? (id === "kaze-gt" ? 1 : 0)) || 0));
  carView.setCar(selectedSpec, selectedSpec.colors[colorIndex].hex);
  rebuildExhaustFx();
  ghostView.setCar(selectedSpec, 0x9fd8e8);
  audio.setCar(selectedSpec);
  resetCarAtStart();
  refreshGarage();
  void audio.start().then(() => { audio.uiClick(); audio.revBlip(); }).catch(() => undefined);
}
function selectColor(index: number): void {
  colorIndex = Math.max(0, Math.min(selectedSpec.colors.length - 1, index));
  localStorage.setItem(`arca-sport-color-${selectedSpec.id}`, String(colorIndex));
  carView.setColor(selectedSpec.colors[colorIndex].hex);
  refreshGarage();
}
function cycleCar(step: number): void {
  const index = AVAILABLE_CAR_SPECS.findIndex((entry) => entry.id === selectedSpec.id);
  selectCar(AVAILABLE_CAR_SPECS[
    (index + step + AVAILABLE_CAR_SPECS.length) % AVAILABLE_CAR_SPECS.length].id);
}

$("car-prev").addEventListener("click", () => cycleCar(-1));
$("car-next").addEventListener("click", () => cycleCar(1));
for (const button of document.querySelectorAll<HTMLButtonElement>("#mode-row [data-mode]")) {
  button.addEventListener("click", () => { runMode = button.dataset.mode as RunMode; refreshGarage(); });
}
for (const button of document.querySelectorAll<HTMLButtonElement>("#sector-row [data-sector]")) {
  button.addEventListener("click", () => { practiceSector = Number(button.dataset.sector); refreshGarage(); });
}
$("mute-button").addEventListener("click", () => {
  audio.setMuted(!audio.muted);
  localStorage.setItem("arca-sport-muted", audio.muted ? "1" : "0");
  refreshGarage();
});

canvas.addEventListener("pointerdown", (event) => {
  if (mode !== "menu") return;
  garageOrbit.dragging = true;
  garageOrbit.lastX = event.clientX;
  garageOrbit.lastY = event.clientY;
  garageOrbit.idle = 0;
});
window.addEventListener("pointermove", (event) => {
  if (!garageOrbit.dragging || mode !== "menu") return;
  garageOrbit.angle -= (event.clientX - garageOrbit.lastX) * 0.008;
  garageOrbit.pitch = THREE.MathUtils.clamp(garageOrbit.pitch + (event.clientY - garageOrbit.lastY) * 0.005, 0.08, 0.85);
  garageOrbit.lastX = event.clientX;
  garageOrbit.lastY = event.clientY;
  garageOrbit.idle = 0;
});
window.addEventListener("pointerup", () => { garageOrbit.dragging = false; });
canvas.addEventListener("wheel", (event) => {
  if (mode !== "menu") return;
  garageOrbit.distance = THREE.MathUtils.clamp(garageOrbit.distance + Math.sign(event.deltaY) * 0.7, 5.2, 12);
}, { passive: true });

/* Run flow */
function resetCarAtStart(): void {
  car = createCarState(selectedSpec);
  if (runMode === "practice" && practiceSector > 0) {
    resetCarToStation(car, (TRACK_LENGTH * practiceSector) / 3);
  }
  previousCar = cloneCarState(car);
  renderCar = cloneCarState(car);
  accumulator = 0;
  shake = 0;
  keyboardSteer = 0;
}

function resetRun(): void {
  tireFx.clear();
  resetCarAtStart();
  lapTracker.reset(recordsFor(selectedSpec.id).bestLap);
  driftTracker.reset();
  ghostRecorder.reset();
  inputFrames = [];
  runStats.topSpeedKmh = 0;
  runStats.offroadSeconds = 0;
  runStats.contacts = 0;
  runStats.driftAtLapStart = 0;
  runStats.sectorSplits = [];
  runStats.lastSector = 1;
  snapCameraBehindCar();
  updateHud(true);
}

async function startGame(): Promise<void> {
  // Driving budget is hard: any residual streaming work gets 1.5 ms
  // per frame so it can never starve render or input again.
  startupScheduler.setBudgetMs(1.5);
  lockForDrive();
  // Audio must never gate entering the game: a suspended context
  // whose resume promise never settles would leave the ready click
  // dead. Start it beside the transition, not in front of it.
  void audio.start()
    .then(() => { audio.setMuted(audio.muted); audio.uiClick(); })
    .catch(() => { /* silent run beats a stuck ready screen */ });
  resetRun();
  mode = "playing";
  document.body.classList.add("playing");
  menu.classList.add("hidden");
  pausePanel.classList.add("hidden");
  resultsPanel.classList.add("hidden");
  hud.classList.remove("hidden");
  touchControls.classList.toggle("hidden", !isTouchDevice);
  carView.setViewMode(CAMERA_VIEWS[cameraMode]);
  showCenter(runMode === "drift" ? "DRIFT" : "GO", 1.1);
}

function pauseGame(): void {
  if (mode !== "playing") return;
  mouseLook.exitLock("pause");
  mode = "paused";
  $("pause-title").textContent = `${selectedSpec.name} · ${RUN_MODE_LABEL[runMode]}`;
  pausePanel.classList.remove("hidden");
  touchControls.classList.add("hidden");
  audio.update(car, 0, false);
}
function resumeGame(): void {
  if (mode !== "paused" && mode !== "results") return;
  mode = "playing";
  pausePanel.classList.add("hidden");
  resultsPanel.classList.add("hidden");
  touchControls.classList.toggle("hidden", !isTouchDevice);
  void audio.start();
}
function returnToMenu(): void {
  mouseLook.exitLock("menu");
  mouseLook.setDriving(false);
  mouseLook.recenter(true);
  mode = "menu";
  document.body.classList.remove("playing");
  resetCarAtStart();
  pausePanel.classList.add("hidden");
  resultsPanel.classList.add("hidden");
  hud.classList.add("hidden");
  touchControls.classList.add("hidden");
  menu.classList.remove("hidden");
  carView.setViewMode("exterior");
  refreshGarage();
  audio.update(car, 0, false);
}
function recoverCar(): void {
  if (mode !== "playing") return;
  const sectorStart = Math.floor((car.station / TRACK_LENGTH) * 3) / 3;
  resetCarToStation(car, TRACK_LENGTH * sectorStart);
  previousCar = cloneCarState(car);
  renderCar = cloneCarState(car);
  accumulator = 0;
  snapCameraBehindCar();
  showToast("Recovered to sector start");
}
function cycleCamera(): void {
  mouseLook.recenter();
  cameraMode = (cameraMode + 1) % CAMERA_NAMES.length;
  carView.setViewMode(CAMERA_VIEWS[cameraMode]);
  showToast(CAMERA_NAMES[cameraMode], 1.2);
}

/* Input */
const padPrev = new Set<number>();
function padPressed(pad: Gamepad, index: number): boolean {
  const pressed = Boolean(pad.buttons[index]?.pressed);
  const was = padPrev.has(index);
  if (pressed) padPrev.add(index); else padPrev.delete(index);
  return pressed && !was;
}

function readInput(dt: number): CarInput {
  const left = keys.has("KeyA") || keys.has("ArrowLeft") || touch.left;
  const right = keys.has("KeyD") || keys.has("ArrowRight") || touch.right;
  const keyboardTarget = (right ? 1 : 0) - (left ? 1 : 0);
  // Keyboard and touch buttons are binary, so this ramp is their analog
  // filter, but it sits in series with the steering rack in the sim. The
  // old 6.8/s attack stacked with a slow rack and felt heavy. Attack is
  // quicker now, release and reversal quicker still so the wheel centers
  // and opposite lock arrives in time to catch a slide, and a mild
  // exponent lifts the first part of the travel so a tap registers.
  const reversingInput =
    keyboardTarget !== 0 && keyboardSteer !== 0 &&
    Math.sign(keyboardTarget) !== Math.sign(keyboardSteer);
  const counterInput =
    keyboardTarget !== 0 &&
    Math.sign(keyboardTarget) === Math.sign(car.slipAngle) &&
    Math.abs(car.slipAngle) > 0.12 &&
    Math.abs(car.forwardSpeed) > 8;
  const steerRate = counterInput ? 26 : keyboardTarget === 0 ? 20 : reversingInput ? 26 : 12.5;
  keyboardSteer += THREE.MathUtils.clamp(keyboardTarget - keyboardSteer, -steerRate * dt, steerRate * dt);

  // Sim now shapes centre demand, so the keyboard curve no longer
  // lifts taps; a mild exponent keeps a tap calm at top speed.
  let steer = Math.sign(keyboardSteer) * Math.pow(Math.abs(keyboardSteer), 1.05);
  let throttle = keys.has("KeyW") || keys.has("ArrowUp") || touch.throttle ? 1 : 0;
  let brake = keys.has("KeyS") || keys.has("ArrowDown") || touch.brake ? 1 : 0;
  let handbrake = keys.has("Space") || touch.handbrake;
  let nitro = keys.has("ShiftLeft") || keys.has("ShiftRight") || touch.nitro;

  const gamepads = navigator.getGamepads ? navigator.getGamepads() : [];
  for (const pad of gamepads) {
    if (!pad?.connected) continue;
    const axis = pad.axes[0] ?? 0;
    // Rescale past the deadzone instead of jumping, keep the curve close
    // to linear so small stick movements steer, and reach full lock just
    // before the stick hits its stop.
    const pastDeadzone = THREE.MathUtils.clamp((Math.abs(axis) - 0.06) / 0.94, 0, 1);
    const shaped = Math.sign(axis) * Math.pow(pastDeadzone, 1.15);
    if (pastDeadzone > 0) steer = THREE.MathUtils.clamp(shaped * 1.06, -1, 1);
    throttle = Math.max(throttle, pad.buttons[7]?.value ?? 0);
    brake = Math.max(brake, pad.buttons[6]?.value ?? 0);
    handbrake ||= Boolean(pad.buttons[0]?.pressed || pad.buttons[1]?.pressed);
    nitro ||= Boolean(pad.buttons[5]?.pressed);
    mouseLook.feedStick(pad.axes[2] ?? 0, pad.axes[3] ?? 0, dt);
    if (mode === "playing") {
      if (padPressed(pad, 3)) cycleCamera();
      if (padPressed(pad, 2)) recoverCar();
      if (padPressed(pad, 9)) pauseGame();
    } else if (mode === "menu") {
      if (padPressed(pad, 14)) cycleCar(-1);
      if (padPressed(pad, 15)) cycleCar(1);
      if (padPressed(pad, 0)) void startGame();
    } else if (padPressed(pad, 9) || padPressed(pad, 0)) {
      resumeGame();
    }
    break;
  }
  return { steer, throttle, brake, handbrake, nitro };
}

window.addEventListener("keydown", (event) => {
  if (["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Space"].includes(event.code)) event.preventDefault();
  if (event.repeat) return;
  keys.add(event.code);
  if (mode === "menu") {
    if (event.code === "Enter") void startGame();
    if (event.code === "ArrowLeft" || event.code === "KeyA") cycleCar(-1);
    if (event.code === "ArrowRight" || event.code === "KeyD") cycleCar(1);
    if (event.code === "KeyQ") selectColor((colorIndex + selectedSpec.colors.length - 1) % selectedSpec.colors.length);
    if (event.code === "KeyE") selectColor((colorIndex + 1) % selectedSpec.colors.length);
    const modeKeys: Record<string, RunMode> = { Digit1: "time", Digit2: "drift", Digit3: "free", Digit4: "practice" };
    if (modeKeys[event.code]) { runMode = modeKeys[event.code]; refreshGarage(); }
    if (event.code === "KeyH" && !event.repeat) { void audio.start(); audio.hornStart(); }
    if (event.code === "KeyG" && !event.repeat) { void audio.start(); audio.freeRev(true, 1); }
    return;
  }
  if (event.code === "Escape" || event.code === "KeyP") {
    if (mode === "playing") pauseGame();
    else resumeGame();
    return;
  }
  if (mode !== "playing") return;
  if (event.code === "KeyR" && event.shiftKey) { resetRun(); showCenter("RESTART", 1); }
  if (event.code === "Backspace") recoverCar();
  if (event.code === "KeyC") cycleCamera();
  if (event.code === "KeyM") {
    audio.setMuted(!audio.muted);
    localStorage.setItem("arca-sport-muted", audio.muted ? "1" : "0");
    showToast(audio.muted ? "Audio muted" : "Audio on", 1.2);
  }
  if (event.code === "KeyH" && !event.repeat) { void audio.start(); audio.hornStart(); }
  if (event.code === "KeyG" && !event.repeat) { void audio.start(); audio.freeRev(true, 1); }
  if (event.code === "KeyO" || event.code === "F3") {
    overlay = !overlay;
    perfPanel.classList.toggle("hidden", !overlay);
  }
});
window.addEventListener("keyup", (event) => {
  keys.delete(event.code);
  if (event.code === "KeyH") audio.hornStop();
  if (event.code === "KeyG") audio.freeRev(false);
});
window.addEventListener("blur", () => { keys.clear(); audio.hornStop(); audio.freeRev(false); });
document.addEventListener("visibilitychange", () => {
  if (document.hidden && mode === "playing") pauseGame();
});

for (const button of document.querySelectorAll<HTMLButtonElement>("[data-touch]")) {
  const action = button.dataset.touch as keyof typeof touch;
  const set = (value: boolean) => {
    touch[action] = value;
    button.classList.toggle("active", value);
  };
  button.addEventListener("pointerdown", (event) => {
    event.preventDefault();
    button.setPointerCapture(event.pointerId);
    set(true);
  });
  for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
    button.addEventListener(type, () => set(false));
  }
  button.addEventListener("contextmenu", (event) => event.preventDefault());
}

$("start-button").addEventListener("click", () => void startGame());
$("resume-button").addEventListener("click", () => { lockForDrive(); resumeGame(); });
$("restart-button").addEventListener("click", () => { lockForDrive(); resetRun(); resumeGame(); showCenter("RESTART", 1); });
$("camera-button").addEventListener("click", () => { lockForDrive(); cycleCamera(); resumeGame(); });
$("menu-button").addEventListener("click", returnToMenu);
$("pause-button").addEventListener("click", pauseGame);
$("results-continue").addEventListener("click", () => { lockForDrive(); resumeGame(); });
$("results-retry").addEventListener("click", () => { lockForDrive(); resetRun(); resumeGame(); showCenter("RESTART", 1); });
$("results-garage").addEventListener("click", returnToMenu);
$("overlay-button").addEventListener("click", () => {
  overlay = !overlay;
  perfPanel.classList.toggle("hidden", !overlay);
  showToast(overlay ? "Performance overlay on" : "Performance overlay off", 1.4);
});
const timeSelect = document.getElementById("time-select") as HTMLSelectElement | null;
if (timeSelect) {
  const savedTime = localStorage.getItem("arca-sport-time");
  if (savedTime === "golden" || savedTime === "dusk" || savedTime === "morning") timeSelect.value = savedTime;
  const applyTime = () => {
    const value = timeSelect.value as "morning" | "golden" | "dusk";
    localStorage.setItem("arca-sport-time", value);
    world.setTimeOfDay(value);
  };
  timeSelect.addEventListener("change", applyTime);
  applyTime();
}
qualitySelect.addEventListener("change", () => applyQuality(qualitySelect.value as QualityName));
pauseQualitySelect.addEventListener("change", () => applyQuality(pauseQualitySelect.value as QualityName));
postSelect.addEventListener("change", () => {
  desktopSettings.post = postSelect.value;
  localStorage.setItem("arca-sport-post", desktopSettings.post);
  configurePost();
});
reflectionSelect.addEventListener("change", () => {
  desktopSettings.reflections = reflectionSelect.value;
  localStorage.setItem("arca-sport-reflections", desktopSettings.reflections);
});
frameCapSelect.addEventListener("change", () => {
  desktopSettings.frameCap = Number(frameCapSelect.value) || 0;
  localStorage.setItem("arca-sport-frame-cap", String(desktopSettings.frameCap));
});
grassSelect.addEventListener("change", () => {
  desktopSettings.grass = Number(grassSelect.value) || 1;
  localStorage.setItem("arca-sport-grass", String(desktopSettings.grass));
  applyQuality(quality, false);
});
perfPanel.classList.toggle("hidden", !overlay);

/* HUD */
function percentile(values: number[], p: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * p))];
}
let perfDatasetTimer = 0;
function updatePerf(): void {
  // Machine readable perf budget for capture tooling, updated
  // four times a second whether or not the overlay is shown:
  // draw and triangle totals include shadow, reflection and
  // post passes, so they read against the 140 draw and 650k
  // triangle budgets as a whole frame submission count.
  const nowMs = performance.now();
  if (nowMs - perfDatasetTimer > 250) {
    perfDatasetTimer = nowMs;
    const info = renderer.info.render;
    const data = document.body.dataset;
    data.arcaSubmitMs = renderMs.toFixed(2);
    data.arcaSimMs = simMs.toFixed(2);
    data.arcaFrameP50Ms = percentile(frameTimes, 0.5).toFixed(1);
    data.arcaFrameP95Ms = percentile(frameTimes, 0.95).toFixed(1);
    data.arcaComposerSamples = String(composerSampleCount);
    data.arcaPostTier = String(postEnabled ? QUALITY_PROFILES[quality].postTier : 0);
    data.arcaShadowMap = String(QUALITY_PROFILES[quality].shadowMap);
    data.arcaFrameCap = String(desktopSettings.frameCap);
    data.arcaPerfBudget = JSON.stringify({
      drawCalls: info.calls, drawBudget: 140,
      triangles: info.triangles, triangleBudget: 650000,
      submitMs: Math.round(renderMs * 100) / 100, submitBudgetMs: 8,
      quality, renderWidth: canvas.width, renderHeight: canvas.height,
      governor: governor.scale, frameCap: desktopSettings.frameCap,
      composerSamples: composerSampleCount,
      postTier: postEnabled ? QUALITY_PROFILES[quality].postTier : 0,
      shadowMap: QUALITY_PROFILES[quality].shadowMap,
      reflectionTier: QUALITY_PROFILES[quality].reflectionTier
    });
  }
  if (!overlay) return;
  const info = renderer.info.render;
  const fps = 1000 / Math.max(1, percentile(frameTimes, 0.5));
  perfPanel.textContent =
    `${quality.toUpperCase()} · ${fps.toFixed(0)} FPS · p50 ${percentile(frameTimes, 0.5).toFixed(1)} ms · p95 ${percentile(frameTimes, 0.95).toFixed(1)} · p99 ${percentile(frameTimes, 0.99).toFixed(1)}\n` +
    `sim ${simMs.toFixed(2)} ms · submit ${renderMs.toFixed(2)} ms · draw ${info.calls} · tri ${Math.round(info.triangles / 1000)}k · render ${canvas.width}x${canvas.height} · governor ${governor.scale.toFixed(2)} · cap ${desktopSettings.frameCap || "off"} · post ${postEnabled ? QUALITY_PROFILES[quality].postTier : 0} · shadow ${QUALITY_PROFILES[quality].shadowMap} · smoke ${tireFx.stats.smokeParticles} · spray ${tireFx.stats.sprayParticles}\n` +
    `gate suppressed ${document.body.dataset.arcaGateSuppressed ?? "?"} · authored ${document.body.dataset.arcaAuthoredAssets ?? "?"}/${document.body.dataset.arcaAuthoredTotal ?? "?"} ${document.body.dataset.arcaAuthoredProgress ?? "?"} · authored failures ${document.body.dataset.arcaAuthoredAssetFailures ?? "?"} · textures ${document.body.dataset.arcaTexturesReady ?? "0"}\n` +
    `${selectedSpec.name} · ${renderCar.surface} · ${Math.round(Math.hypot(renderCar.forwardSpeed, renderCar.sideSpeed) * 3.6)} km/h · slip ${(Math.abs(renderCar.slipAngle) * 57.3).toFixed(0)} deg · road pitch ${(renderCar.groundPitch * 57.3).toFixed(1)} deg · lateral ${renderCar.lateral.toFixed(1)} m`;
}

const minimap = $("minimap") as HTMLCanvasElement;
const minimapCtx = minimap.getContext("2d");
const trackBounds = TRACK_SAMPLES.reduce(
  (bounds, sample) => ({
    minX: Math.min(bounds.minX, sample.x), maxX: Math.max(bounds.maxX, sample.x),
    minZ: Math.min(bounds.minZ, sample.z), maxZ: Math.max(bounds.maxZ, sample.z)
  }),
  { minX: Infinity, maxX: -Infinity, minZ: Infinity, maxZ: -Infinity }
);
function mapPoint(x: number, z: number): [number, number] {
  const pad = 12;
  const scale = Math.min(
    (minimap.width - pad * 2) / (trackBounds.maxX - trackBounds.minX),
    (minimap.height - pad * 2) / (trackBounds.maxZ - trackBounds.minZ)
  );
  const offsetX = (minimap.width - (trackBounds.maxX - trackBounds.minX) * scale) / 2;
  const offsetY = (minimap.height - (trackBounds.maxZ - trackBounds.minZ) * scale) / 2;
  return [offsetX + (x - trackBounds.minX) * scale, offsetY + (z - trackBounds.minZ) * scale];
}
function drawMinimap(ghost: GhostSample | null): void {
  if (!minimapCtx) return;
  const ctx = minimapCtx;
  ctx.clearRect(0, 0, minimap.width, minimap.height);
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  ctx.beginPath();
  TRACK_SAMPLES.forEach((sample, index) => {
    if (index % 10 !== 0) return;
    const [x, y] = mapPoint(sample.x, sample.z);
    if (index === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.closePath();
  ctx.strokeStyle = "rgba(6,16,22,0.55)";
  ctx.lineWidth = 7;
  ctx.stroke();
  ctx.strokeStyle = "rgba(245,241,230,0.92)";
  ctx.lineWidth = 2.4;
  ctx.stroke();
  const start = TRACK_SAMPLES[0];
  const [sx, sy] = mapPoint(start.x, start.z);
  ctx.fillStyle = "#ffb454";
  ctx.fillRect(sx - 4, sy - 4, 8, 8);
  if (ghost) {
    const [gx, gy] = mapPoint(ghost.x, ghost.z);
    ctx.fillStyle = "#8ed8ff";
    ctx.beginPath(); ctx.arc(gx, gy, 4, 0, Math.PI * 2); ctx.fill();
  }
  const [cx, cy] = mapPoint(renderCar.x, renderCar.z);
  ctx.fillStyle = "#ff6b3d";
  ctx.strokeStyle = "#fff";
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.arc(cx, cy, 5.5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
}

let lastComboShown = 1;
function updateHud(force = false): void {
  const speedKmh = Math.round(Math.abs(renderCar.forwardSpeed) * 3.6);
  $("speed-value").textContent = String(speedKmh);
  const rpmFraction = THREE.MathUtils.clamp(
    (renderCar.rpm - selectedSpec.idleRpm) / Math.max(1000, selectedSpec.redline - selectedSpec.idleRpm), 0.03, 1);
  $("rpm-bar").style.width = `${rpmFraction * 100}%`;
  $("tach-needle").style.transform = `rotate(${-118 + rpmFraction * 236}deg)`;
  const boostBar = $("boost-bar");
  const boostLabel = $("boost-label");
  if (renderCar.nitroActive) {
    boostLabel.textContent = "BOOST";
    boostLabel.classList.remove("cooldown");
    boostBar.style.width = `${THREE.MathUtils.clamp(renderCar.nitroTime / selectedSpec.boostDuration, 0, 1) * 100}%`;
  } else if (renderCar.nitroCooldown > 0) {
    boostLabel.textContent = `BOOST ${renderCar.nitroCooldown.toFixed(1)}`;
    boostLabel.classList.add("cooldown");
    boostBar.style.width = `${(1 - renderCar.nitroCooldown / Math.max(0.1, selectedSpec.boostCooldown + selectedSpec.boostDuration)) * 100}%`;
  } else {
    boostLabel.textContent = "BOOST READY";
    boostLabel.classList.remove("cooldown");
    boostBar.style.width = "100%";
  }
  if (!force && hudTimer > 0) return;
  const lap = lapTracker.state;
  const drift = driftTracker.state;
  $("lap-line").textContent = `Lap ${lap.lap} · Sector ${lap.sector}${lap.wrongWay ? " · WRONG WAY" : ""}`;
  $("lap-time").textContent = formatTime(lap.lapTime);
  const deltaLine = $("delta-line");
  if (lap.bestLap && lap.running && lap.progress > 0.03 && lap.progress < 0.99) {
    const delta = lap.lapTime - lap.bestLap * lap.progress;
    deltaLine.textContent = `${delta <= 0 ? "-" : "+"}${Math.abs(delta).toFixed(2)} vs best pace`;
    deltaLine.className = delta <= 0 ? "good" : "bad";
  } else {
    deltaLine.textContent = "";
    deltaLine.className = "";
  }
  $("best-line").textContent = `Best ${formatTime(lap.bestLap)}${lap.lastLap ? ` · Last ${formatTime(lap.lastLap)}` : ""}`;
  $("sector-line").textContent = [0, 1, 2].map((index) => {
    const value = runStats.sectorSplits[index] ?? lap.bestSectors[index];
    return `S${index + 1} ${value ? formatTime(value) : "--"}`;
  }).join(" · ");
  $("drift-score").textContent = Math.round(drift.score).toLocaleString("en-US");
  $("drift-combo").textContent = drift.active
    ? `DRIFT x${drift.combo.toFixed(1)} · ${Math.round(drift.currentDistance)} m`
    : `Combo x${drift.combo.toFixed(1)} · Best x${drift.bestCombo.toFixed(1)}`;
  if (drift.combo > lastComboShown + 0.01) showDriftPopup(`COMBO x${drift.combo.toFixed(1)}`);
  lastComboShown = drift.combo;
  $("surface-line").textContent = renderCar.surface;
  $("gear").textContent = renderCar.gear === -1 ? "R" : renderCar.gear === 0 ? "N" : String(renderCar.gear);
}

/* Camera */
const cameraPosition = new THREE.Vector3(-233, 8.5, 186);
const cameraTarget = new THREE.Vector3(-216, 4.2, 194);
const desiredCamera = new THREE.Vector3();
const desiredTarget = new THREE.Vector3();
// Chase rig state. Only the rig angle and its distance and height scalars
// are smoothed; the rig position itself is anchored to the car every
// frame. Smoothing the world position toward a desired point that moves
// with the car left a steady lag of speed / blendRate behind that point,
// about 5.6 m at 30 m/s, which is why throttle used to pull the camera
// away and shrink the car.
let chaseAngle = 0;
let chaseAngularVelocity = 0;
let chaseDistance = 5.85;
let chaseHeight = 1.78;
let chaseAnchored = false;

function snapCameraBehindCar(): void {
  mouseLook.recenter(true);
  const fx = Math.cos(renderCar.yaw);
  const fz = Math.sin(renderCar.yaw);
  chaseAngle = renderCar.yaw;
  chaseAngularVelocity = 0;
  chaseDistance = 5.85;
  chaseHeight = 1.78;
  cameraPosition.set(renderCar.x - fx * 5.85, renderCar.y + 1.78, renderCar.z - fz * 5.85);
  cameraTarget.set(renderCar.x + fx * 6.2, renderCar.y + 0.92, renderCar.z + fz * 6.2);
}

function updateCamera(dt: number): void {
  const speed = Math.hypot(renderCar.forwardSpeed, renderCar.sideSpeed);
  const fx = Math.cos(renderCar.yaw);
  const fz = Math.sin(renderCar.yaw);
  const rx = -fz;
  const rz = fx;
  let snap = Boolean(params.get("view"));
  chaseAnchored = false;

  if (mode === "menu") {
    if (!params.get("view")) garageOrbit.idle += dt;
    if (!garageOrbit.dragging && garageOrbit.idle > 6) garageOrbit.angle += dt * 0.07;
    const angle = renderCar.yaw + garageOrbit.angle;
    const horizontal = Math.cos(garageOrbit.pitch) * garageOrbit.distance;
    desiredCamera.set(
      renderCar.x + Math.cos(angle) * horizontal,
      renderCar.y + 0.7 + Math.sin(garageOrbit.pitch) * garageOrbit.distance,
      renderCar.z + Math.sin(angle) * horizontal
    );
    // Shift the look target toward the garage panel so the hero car sits
    // in the open left half of the frame on wide screens.
    const shift = params.get("panel") === "0" ? 0 : window.innerWidth > 1100 ? 0.95 : window.innerWidth > 760 ? 0.52 : 0;
    const camRightX = Math.sin(angle);
    const camRightZ = -Math.cos(angle);
    desiredTarget.set(
      renderCar.x + camRightX * shift,
      renderCar.y + 0.58,
      renderCar.z + camRightZ * shift
    );
    camera.fov = THREE.MathUtils.lerp(camera.fov, 38, 1 - Math.exp(-dt * 2.5));
  } else if (cameraMode === 2 || cameraMode === 3 || cameraMode === 4) {
    // Kaze eye sits where the authored seat puts a driver: cushion
    // center near x -0.10, backrest top near x -0.68, wheel center
    // x 0.33 y 0.88 rim radius 0.18. Feel batch 4 measured the old
    // eye at x -0.16 as the root of the frame edge artifacts: it sat
    // over the cushion front edge, only 0.39 m behind the rear view
    // mirror and 0.37 m left of it, so the mirror hung 43 degrees
    // right at the frame edge subtending about 24 degrees, and the
    // left side mirror sat 40 degrees left. From x -0.44 y 1.16 the
    // mirror is 0.63 m ahead at 30 degrees right and about 19
    // degrees wide, the side mirror 32 degrees left, the rim about
    // 29 degrees across with its top 5 degrees under center, and the
    // dash brow and screen top about 10 degrees under center, so the
    // road reads over the wheel with dash, wheel and mirrors inside
    // the frame instead of crowding its edges. The roof header band
    // a rearward eye would otherwise reveal is hidden by the cockpit
    // roof material split in carView.
    const cockpitEye: Record<string, [number, number]> = {
      "kaze-gt": [-0.44, 1.16], "mistral-w16": [-0.50, 1.13],
      "sakura-rz": [-0.64, 1.05], "toro-v12": [-0.06, 1.01]
    };
    const eye = cockpitEye[selectedSpec.id] ?? [-0.45, 1.10];
    const localX = cameraMode === 2 ? selectedSpec.frontAxle - 0.55
      : cameraMode === 3 ? eye[0] : selectedSpec.length / 2 + 0.18;
    const localY = cameraMode === 2 ? 1.06 : cameraMode === 3 ? eye[1] : 0.46;
    const localZ = cameraMode === 3 ? -0.37 : 0;
    desiredCamera.set(
      renderCar.x + fx * localX + rx * localZ,
      renderCar.y + localY,
      renderCar.z + fz * localX + rz * localZ
    );
    const lookSide = THREE.MathUtils.clamp(renderCar.slipAngle, -0.5, 0.5) * 14;
    const eyeLook = mouseLook.update(mode === "playing" ? dt : 0, {
      baseYaw: renderCar.yaw, speedMps: speed
    });
    const eyeAngle = renderCar.yaw + eyeLook.yawOffset;
    desiredTarget.set(
      renderCar.x + Math.cos(eyeAngle) * 42 + rx * lookSide * (1 - Math.min(1, Math.abs(eyeLook.yawOffset))),
      // Cockpit pitch is about 0.85 degrees down from the Kaze eye, so
      // the horizon sits just above frame center and the road, not the
      // sky, owns the middle of the windshield.
      renderCar.y + (cameraMode === 4 ? 0.55 : cameraMode === 3 ? 0.52 : 0.82) +
        Math.tan(eyeLook.pitchOffset) * 42,
      renderCar.z + Math.sin(eyeAngle) * 42 + rz * lookSide * (1 - Math.min(1, Math.abs(eyeLook.yawOffset)))
    );
    snap = true;
    // Cockpit base FOV 65 with the seat eye: at 68 the dash corners
    // and door tops stretched at the edges and the mirror still rode
    // the right border. 65 keeps wheel, mirrors and A pillars in
    // frame at 16:9 (about 96 degrees horizontal) with less dash
    // distortion. Speed adds less than before so the interior does
    // not swim.
    const targetFov = cameraMode === 3
      ? 65 + Math.min(6, speed * 0.12) + (renderCar.nitroActive ? 2 : 0)
      : 68 + Math.min(9, speed * 0.17) + (renderCar.nitroActive ? 6 : 0);
    camera.fov = THREE.MathUtils.lerp(camera.fov, targetFov, 1 - Math.exp(-dt * 4));
  } else {
    // Anchored chase rig: smooth the follow angle and the distance and
    // height scalars, then place the camera relative to the car. There
    // is no translational lag, so accelerating cannot stretch the gap.
    // Distance and FOV growth with speed are small and slow, a hint of
    // pace rather than the car shrinking away: at 55 m/s the rig is
    // 6.40 m back at FOV 62, against an effective 18.4 m at FOV 66 for
    // the old lagging rig.
    chaseAnchored = true;
    const velocityAngle = speed > 4 ? Math.atan2(renderCar.vz, renderCar.vx) : renderCar.yaw;
    let angleDelta = velocityAngle - renderCar.yaw;
    while (angleDelta > Math.PI) angleDelta -= Math.PI * 2;
    while (angleDelta < -Math.PI) angleDelta += Math.PI * 2;
    // Follow the direction of travel through a drift so the camera looks
    // at the exit and shows the flank, fading in with forward speed so
    // parking and reversing keep the camera behind the nose.
    const travelFade = THREE.MathUtils.clamp((renderCar.forwardSpeed - 2) / 7, 0, 1);
    const driftAngle = THREE.MathUtils.clamp(angleDelta, -0.85, 0.85);
    const slipDepth = THREE.MathUtils.clamp((Math.abs(driftAngle) - 0.12) / 0.45, 0, 1);
    const followFactor = 0.6 + 0.3 * slipDepth;
    const desiredAngle = renderCar.yaw + driftAngle * followFactor * travelFade;
    let chaseDelta = desiredAngle - chaseAngle;
    while (chaseDelta > Math.PI) chaseDelta -= Math.PI * 2;
    while (chaseDelta < -Math.PI) chaseDelta += Math.PI * 2;
    if (snap || Math.abs(chaseDelta) > 2.2) {
      chaseAngle = desiredAngle;
      chaseAngularVelocity = 0;
    } else {
      const omega = 7.5;
      // Slightly underdamped: the rig arrives with a small settle
      // instead of a linear stop, without stretching the gap.
      const accel = omega * omega * chaseDelta - 2 * 0.84 * omega * chaseAngularVelocity;
      chaseAngularVelocity += accel * dt;
      chaseAngle += chaseAngularVelocity * dt;
    }
    const targetDistance = cameraMode === 1
      ? 9.8 + Math.min(0.7, speed * 0.014)
      : 5.85 + Math.min(0.28, speed * 0.006);
    const targetHeight = cameraMode === 1
      ? 3.6 + Math.min(0.3, speed * 0.006)
      : 1.78 + Math.min(0.2, speed * 0.004);
    const scalarBlend = snap ? 1 : 1 - Math.exp(-dt * 2.2);
    chaseDistance += (targetDistance - chaseDistance) * scalarBlend;
    chaseHeight += (targetHeight - chaseHeight) * scalarBlend;
    const lookAheadBase = 6.2 + Math.min(4.5, speed * 0.11);
    const look = mouseLook.update(mode === "playing" ? dt : 0, {
      baseYaw: chaseAngle, speedMps: speed
    });
    const lookOff = chaseLookOffsets(look, chaseDistance, lookAheadBase);
    const orbitAngle = chaseAngle + lookOff.orbitYawOffset;
    desiredCamera.set(
      renderCar.x - Math.cos(orbitAngle) * chaseDistance,
      renderCar.y + chaseHeight + lookOff.cameraHeightOffset,
      renderCar.z - Math.sin(orbitAngle) * chaseDistance
    );
    // Look a little further toward the velocity vector than the camera
    // axis, with modest speed lookahead, so the car stays a large
    // subject low in frame instead of being pushed down by a far target.
    const lookAngle = chaseAngle + driftAngle * 0.12 * travelFade + lookOff.lookYawOffset;
    const lookAhead = lookAheadBase;
    desiredTarget.set(
      renderCar.x + Math.cos(lookAngle) * lookAhead,
      renderCar.y + 0.92 + lookOff.targetHeightOffset,
      renderCar.z + Math.sin(lookAngle) * lookAhead
    );
    const targetFov = 57 + Math.min(2.5, speed * 0.05) + (renderCar.nitroActive ? 1.5 : 0);
    camera.fov = THREE.MathUtils.lerp(camera.fov, targetFov, 1 - Math.exp(-dt * 2.4));
  }

  if (snap || chaseAnchored) {
    cameraPosition.copy(desiredCamera);
    cameraTarget.copy(desiredTarget);
  } else {
    const positionBlend = 1 - Math.exp(-dt * (mode === "menu" ? 4.5 : 5.4));
    const targetBlend = 1 - Math.exp(-dt * (mode === "menu" ? 5.5 : 8));
    cameraPosition.lerp(desiredCamera, positionBlend);
    cameraTarget.lerp(desiredTarget, targetBlend);
  }
  if (mode !== "menu" && cameraMode < 2) {
    const ground = queryTrack(cameraPosition.x, cameraPosition.z, car.stationIndex).height;
    cameraPosition.y = Math.max(cameraPosition.y, ground + 0.55, renderCar.y + 0.7);
  }
  shake = Math.max(0, shake - dt * 2.6);
  const shakeAmount = shake * shake * 0.15 +
    (mode === "playing" && (renderCar.surface === "gravel" || renderCar.surface === "dirt")
      ? Math.min(0.035, speed * 0.0009) : 0);
  camera.position.copy(cameraPosition);
  camera.position.x += (Math.random() - 0.5) * shakeAmount;
  camera.position.y += (Math.random() - 0.5) * shakeAmount;
  camera.lookAt(cameraTarget);
  camera.updateProjectionMatrix();
}

/* Lap finish and results */
function handleFinishedLap(): void {
  const lap = lapTracker.state;
  if (!lap.finishedLap || lap.lastLap === null) return;
  const lapTime = lap.lastLap;
  const lapDrift = Math.max(0, driftTracker.state.score - runStats.driftAtLapStart);
  const splits = [...runStats.sectorSplits];
  if (splits.length === 2) splits.push(Math.max(0, lapTime - splits[0] - splits[1]));
  const records = recordsFor(selectedSpec.id);
  const isBestLap = records.bestLap === null || lapTime <= records.bestLap + 0.0005;
  const isBestDrift = lapDrift > records.bestDrift;

  if (runMode === "time" || runMode === "drift") {
    if (isBestLap && ghostRecorder.samples.length > 20) {
      records.ghost = [...ghostRecorder.samples];
      try {
        localStorage.setItem(`arca-sport-recording-${selectedSpec.id}`,
          JSON.stringify(encodeInputRecording(inputFrames)));
      } catch { /* recording is a bonus, ghost already saved */ }
    }
    records.bestLap = lap.bestLap;
    records.bestDrift = Math.max(records.bestDrift, lapDrift);
    records.records.unshift({
      mode: runMode,
      lapTime,
      driftScore: Math.round(lapDrift),
      topSpeedKmh: Math.round(runStats.topSpeedKmh),
      date: new Date().toISOString().slice(0, 10)
    });
    records.records = records.records.slice(0, 8);
    saveRecords();

    $("results-kicker").textContent = isBestLap ? "NEW BEST LAP" : isBestDrift ? "NEW BEST DRIFT" : "LAP COMPLETE";
    $("results-title").textContent = runMode === "drift"
      ? `${Math.round(lapDrift).toLocaleString("en-US")} pts`
      : formatTime(lapTime);
    const cell = (label: string, value: string) => `<div class="cell"><span>${label}</span><b>${value}</b></div>`;
    $("results-grid").innerHTML =
      cell("Lap time", formatTime(lapTime)) +
      cell("Drift score", Math.round(lapDrift).toLocaleString("en-US")) +
      cell("Sectors", splits.length === 3 ? splits.map((s) => formatTime(s)).join(" / ") : "Incomplete") +
      cell("Top speed", `${Math.round(runStats.topSpeedKmh)} km/h`) +
      cell("Offroad", `${runStats.offroadSeconds.toFixed(1)} s`) +
      cell("Contacts", String(runStats.contacts)) +
      cell("Best lap", formatTime(records.bestLap)) +
      cell("Best drift", Math.round(records.bestDrift).toLocaleString("en-US"));
    $("results-records").innerHTML =
      `<b>${selectedSpec.name} local records</b><br>` +
      records.records.slice(0, 5).map((record, index) =>
        `${index + 1}. ${RUN_MODE_LABEL[record.mode]} · ${formatTime(record.lapTime)} · ${record.driftScore.toLocaleString("en-US")} pts · ${record.topSpeedKmh} km/h · ${record.date}`
      ).join("<br>");
    mouseLook.exitLock("results");
    mouseLook.setDriving(false);
    mode = "results";
    resultsPanel.classList.remove("hidden");
    touchControls.classList.add("hidden");
    audio.update(car, 0, false);
  } else {
    showCenter(`LAP ${formatTime(lapTime)}`, 2.2);
  }
  ghostRecorder.reset();
  inputFrames = [];
  driftTracker.newLap();
  runStats.driftAtLapStart = driftTracker.state.score;
  runStats.topSpeedKmh = 0;
  runStats.offroadSeconds = 0;
  runStats.contacts = 0;
  runStats.sectorSplits = [];
  runStats.lastSector = 1;
}

/* Staging views for screenshots and checks */
function placeStagingView(): void {
  const view = params.get("view");
  if (!view) return;
  const fractions: Record<string, number> = {
    spawn: 0, harbor: 0.055, bridge: 0.205, forest: 0.52, switchback: 0.52,
    approach: 0.548, hairpin: 0.605, apex: 0.605, drift: 0.605, exit: 0.668,
    coast: 0.86, cockpit: 0.605, touch: 0.585, results: 0, garage: 0,
    coffee: 0.43, highland: 0.43, menu: 0, loading: 0,
    passclimb: 0.43, passhairpin: 0.605, passcrest: 0.68,
    passdescent: 0.80, passcockpit: 0.70
  };
  const fraction = fractions[view] ?? 0;
  resetCarToStation(car, TRACK_LENGTH * fraction);
  const sample = sampleAtDistance(TRACK_LENGTH * fraction);
  if (view === "drift" || view === "hairpin" || view === "apex" ||
      view === "passhairpin") {
    car.yaw = sample.heading + 0.46;
    car.vx = Math.cos(sample.heading) * 23;
    car.vz = Math.sin(sample.heading) * 23;
    car.forwardSpeed = 20;
    car.sideSpeed = -11;
    car.skid = 0.85;
    car.feedbackSkid = 0.85;
    car.steerAngle = -0.44;
    driftTracker.state.score = 18450;
    driftTracker.state.combo = 2.5;
    driftTracker.state.active = true;
    driftTracker.state.currentDistance = 64;
  }
  previousCar = cloneCarState(car);
  renderCar = cloneCarState(car);
  const side = view === "spawn" || view === "harbor" ? 1 : -1;
  const back = view === "approach" || view === "exit" ? 7.2 : 6.2;
  const lateral = view === "approach" || view === "exit" ? 2.9 : 3.2;
  cameraPosition.set(
    car.x - Math.cos(sample.heading) * back + sample.nx * side * lateral,
    car.y + 2.05,
    car.z - Math.sin(sample.heading) * back + sample.nz * side * lateral
  );
  cameraTarget.set(
    car.x + Math.cos(sample.heading) * 11,
    car.y + 0.92,
    car.z + Math.sin(sample.heading) * 11
  );
  if (view === "results") {
    mode = "results";
    menu.classList.add("hidden");
    hud.classList.remove("hidden");
    $("results-kicker").textContent = "NEW BEST LAP";
    $("results-title").textContent = "0:58.214";
    const cell = (label: string, value: string) => `<div class="cell"><span>${label}</span><b>${value}</b></div>`;
    $("results-grid").innerHTML =
      cell("Lap time", "0:58.214") + cell("Drift score", "21,480") +
      cell("Sectors", "0:18.902 / 0:21.377 / 0:17.935") + cell("Top speed", "238 km/h") +
      cell("Offroad", "1.2 s") + cell("Contacts", "0") +
      cell("Best lap", "0:58.214") + cell("Best drift", "21,480");
    $("results-records").innerHTML = `<b>${selectedSpec.name} local records</b><br>1. TIME ATTACK · 0:58.214 · 21,480 pts · 238 km/h`;
    resultsPanel.classList.remove("hidden");
  }
}

applyQuality(quality, false);
refreshGarage();
// Staging tire effects: ?fx=drift or ?fx=mud pre-rolls marks and spray
// along the approach so captures show persistent road marks.
{
  const fx = params.get("fx");
  if (fx === "exhaust" || fx === "smoke") {
    // Staging diagnostics for the 0.11.0 batch: a held bang flame and
    // a pre-rolled drift smoke cloud, so captures show the effect
    // without driving input on software rendering.
    car.exhaustEnergy = 0.9;
    car.exhaustFlame = 1;
    car.exhaustBang = 1;
    car.exhaustPop = 1;
    renderCar = cloneCarState(car);
    const sim = cloneCarState(renderCar);
    sim.surface = "asphalt";
    sim.skid = 0.92; sim.feedbackSkid = 0.92; sim.wheelSlip = 0.55;
    sim.handbrakeLock = 0.5; sim.throttlePedal = 0.85; sim.slipAngle = 0.44;
    sim.forwardSpeed = 19; sim.sideSpeed = -9;
    sim.vx = Math.cos(sim.yaw) * 19; sim.vz = Math.sin(sim.yaw) * 19;
    sim.exhaustFlame = 1; sim.exhaustBang = 1; sim.exhaustPop = 1;
    const steps = fx === "smoke" ? 110 : 14;
    for (let i = 0; i < steps; i++) effects.update(1 / 60, sim, true, selectedSpec);
  }
  if (fx === "drift" || fx === "mud") {
    const sim = cloneCarState(renderCar);
    const sample = sampleAtDistance(sim.station);
    sim.surface = fx === "mud" ? "dirt" : "asphalt";
    sim.skid = 0.9; sim.feedbackSkid = 0.9; sim.wheelSlip = 0.7; sim.handbrakeLock = 0.6;
    sim.throttlePedal = 0.8; sim.slipAngle = 0.42;
    for (let i = 0; i < 300; i++) {
      const back = (300 - i) * 0.11;
      sim.x = renderCar.x - Math.cos(sample.heading) * back + sample.nx * Math.sin(i * 0.05) * 1.4;
      sim.z = renderCar.z - Math.sin(sample.heading) * back + sample.nz * Math.sin(i * 0.05) * 1.4;
      sim.y = queryTrack(sim.x, sim.z, sim.stationIndex).height;
      sim.yaw = sample.heading + 0.42;
      sim.vx = Math.cos(sample.heading) * 18; sim.vz = Math.sin(sample.heading) * 18;
      sim.forwardSpeed = 16; sim.sideSpeed = -8;
      fillWheelSamples(wheelSamples, sim, selectedSpec);
      for (const wheel of wheelSamples) wheel.y = queryTrack(wheel.x, wheel.z, sim.stationIndex).height;
      tireFx.update(1 / 60, sim, wheelSamples, undefined, { heightAt: tireHeightAt });
    }
    tireFx.writeDataset();
  }
}
resetCarAtStart();
placeStagingView();
const stagingView = params.get("view");
if (params.get("autostart") === "1" || (stagingView && stagingView !== "garage" && stagingView !== "results" && stagingView !== "menu" && stagingView !== "loading")) {
  mode = "playing";
  document.body.classList.add("playing");
  menu.classList.add("hidden");
  hud.classList.remove("hidden");
  touchControls.classList.toggle("hidden", !isTouchDevice);
  carView.setViewMode(CAMERA_VIEWS[cameraMode]);
  if (!params.get("view")) snapCameraBehindCar();
}
if (params.get("panel") === "0") menu.classList.add("hidden");
if (params.get("hud") === "0") {
  hud.classList.add("hidden");
  touchControls.classList.add("hidden");
  $("version").classList.add("hidden");
}
updateHud(true);
drawMinimap(null);

let lastTime = performance.now();
let firstFrame = true;
let frameCount = 0;
const freezeFrames = params.get("freeze") === "1" ? 6 : Number.POSITIVE_INFINITY;
// shot=1 is a staging diagnostic: keep rendering until the photographic
// textures have swapped in and three frames have presented with them,
// then hold that frame so screenshot tools do not race a live loop.
const shotMode = params.get("shot") === "1";
const shotStartedAt = performance.now();
const shotTimeoutMs = Math.max(30000,
  (Number(params.get("shotTimeout")) || 300) * 1000);
let shotFramesAfterReady = 0;

function frame(now: number): void {
  frameCount++;
  // Authored ready means final: placement final after wave 3 (or
  // failed and inventoried), plus the selected hero car present.
  // First placement is wave1 and must never satisfy a gate capture.
  const authoredLoaded = Boolean(
    (document.body.dataset.arcaHeroCarReady === "1" ||
      document.body.dataset.arcaAuthoredKaze) &&
    document.body.dataset.arcaAuthoredFinal === "1");
  const shotWaitMs = performance.now() - shotStartedAt;
  if (shotMode && !(loadingDone && authoredLoaded) && shotWaitMs < shotTimeoutMs) {
    // No scene renders while loading: on software rendering one frame
    // costs seconds and starves the GLB parsing it is waiting for.
    // Progressive waves still place; the settle frames after final
    // present the completed frame.
    lastTime = now;
    requestAnimationFrame(frame);
    return;
  }
  // While the Drive loading card is up, do not render the scene
  // behind it. Full scene frames compete with texture upload and
  // authored wave merges on the main thread and can starve placement
  // for minutes on slow CPUs; the card is the whole screen anyway.
  // The loading timer keeps the bar and stall watchdog moving, and
  // rendering starts at the ready state.
  if (driveIntent && !loadingDone && !shotMode) {
    lastTime = now;
    requestAnimationFrame(frame);
    return;
  }
  // Frame pacing. Skipped callbacks keep lastTime untouched, so
  // simulation time accumulates honestly and speed never slows.
  if (!shotMode && desktopSettings.frameCap > 0 && mode === "playing") {
    const minInterval = 1000 / desktopSettings.frameCap;
    if (now - lastTime < minInterval - 0.6) {
      requestAnimationFrame(frame);
      return;
    }
  }
  const authoredReady = authoredLoaded || shotWaitMs > shotTimeoutMs;
  // Four settle frames for LOD picks and texture upload. The cube
  // reflection probe is skipped in shot mode (refl=1 re-enables it):
  // six extra scene renders per capture bought paint env at the cost
  // of capture timeouts, and HDRI env carries the grade check.
  const holdShot = shotMode && loadingDone && authoredReady && shotFramesAfterReady >= 4;
  if (frameCount < freezeFrames && !holdShot) requestAnimationFrame(frame);
  const rawDt = Math.min(0.1, Math.max(0.0001, (now - lastTime) / 1000));
  lastTime = now;
  const frameMs = rawDt * 1000;
  lastFrameMs = frameMs;
  frameTimes.push(frameMs);
  if (frameTimes.length > 240) frameTimes.shift();
  elapsed += rawDt;
  hudTimer -= rawDt;
  minimapTimer -= rawDt;
  contactCooldown = Math.max(0, contactCooldown - rawDt);
  if (toastTimer > 0) { toastTimer -= rawDt; if (toastTimer <= 0) toast.classList.add("hidden"); }
  if (centerTimer > 0) { centerTimer -= rawDt; if (centerTimer <= 0) centerMessage.classList.add("hidden"); }
  if (popupTimer > 0) { popupTimer -= rawDt; if (popupTimer <= 0) driftPopup.classList.add("hidden"); }

  let input: CarInput = { steer: 0, throttle: 0, brake: 0, handbrake: false, nitro: false };
  const still = params.get("still") === "1" || Boolean(params.get("view"));
  if (mode === "playing" && !still) {
    input = readInput(rawDt);
    accumulator += rawDt;
    const simStart = performance.now();
    let steps = 0;
    let steppedDt = 0;
    while (accumulator >= SIM_STEP && steps < 16) {
      previousCar = cloneCarState(car);
      stepCar(car, input, SIM_STEP, selectedSpec);
      if (inputFrames.length < 24000) inputFrames.push({ ...input });
      accumulator -= SIM_STEP;
      steppedDt += SIM_STEP;
      steps++;
      if (car.contact && contactCooldown <= 0) {
        shake = Math.min(1, 0.28 + car.contactSpeed * 0.085);
        contactCooldown = 0.35;
        runStats.contacts++;
        audio.collision(Math.min(1, car.contactSpeed / 11));
        if (car.contactSpeed > 5) showToast("Barrier contact. Combo reset.", 1.4);
      }
    }
    if (steps >= 16) accumulator = 0;
    simMs = performance.now() - simStart;
    const alpha = THREE.MathUtils.clamp(accumulator / SIM_STEP, 0, 1);
    renderCar = interpolateCar(previousCar, car, alpha);

    const speed = Math.hypot(car.forwardSpeed, car.sideSpeed);
    runStats.topSpeedKmh = Math.max(runStats.topSpeedKmh, speed * 3.6);
    if (Math.abs(car.lateral) > 5.7 && speed > 4) runStats.offroadSeconds += steppedDt;
    lapTracker.update(steppedDt, car.station, speed, input.throttle);
    const lap = lapTracker.state;
    if (lap.sector > runStats.lastSector && lap.running) {
      runStats.sectorSplits.push(lap.lapTime - runStats.sectorSplits.reduce((a, b) => a + b, 0));
      runStats.lastSector = lap.sector;
      showToast(`Sector ${lap.sector - 1} ${formatTime(runStats.sectorSplits[runStats.sectorSplits.length - 1])}`, 1.6);
    }
    driftTracker.update(steppedDt, speed, car.slipAngle, car.station, car.contact);
    if (lap.running) {
      ghostRecorder.record(steppedDt, {
        t: lap.lapTime, x: car.x, y: car.y, z: car.z, yaw: car.yaw, steer: car.steerAngle
      });
    }
    handleFinishedLap();
    if (lap.wrongWay && mode === "playing") showCenter("WRONG WAY", 0.25);
    effects.update(rawDt, renderCar, input.handbrake, selectedSpec);
    fillWheelSamples(wheelSamples, renderCar, selectedSpec);
    for (const wheel of wheelSamples) {
      wheel.y = queryTrack(wheel.x, wheel.z, car.stationIndex).height;
    }
    tireFx.setViewport(canvas.height, camera.fov);
    tireFx.update(rawDt, renderCar, wheelSamples, undefined, { heightAt: tireHeightAt });
    document.body.dataset.arcaSmokeActive = String(tireFx.stats.smokeParticles);
    document.body.dataset.arcaSparkActive = String(effects.sparkActive);
    document.body.dataset.arcaMarkSegments = String(tireFx.stats.markSegments);
    document.body.dataset.arcaExhaustBangs = String(car.exhaustBangCount);
    audio.setSurfaceSound({
      ...SURFACE_GRAMMAR[renderCar.surface].audio,
      sprayIntensity: tireFx.stats.sprayIntensity
    });
    splatterTimer -= rawDt;
    if (splatterTimer <= 0) { splatterTimer = 0.25; applySplatter(); }
    // Engine load, not the raw binary key: pedal ramp and shift cut
    // dip live in the sim state, so sound load follows physics load
    // instead of stepping the frame the key lands.
    audio.update(renderCar, renderCar.engineLoad, mode === "playing", rawDt);
    const speedLines = document.getElementById("speed-lines");
    if (speedLines) {
      const pace = Math.hypot(renderCar.vx, renderCar.vz);
      speedLines.style.opacity = String(renderCar.nitroActive
        ? Math.min(0.85, 0.35 + pace / 90) : Math.max(0, (pace - 62) / 90));
    }
    if (governor.update(frameMs, rawDt)) resize();
  } else {
    renderCar = cloneCarState(car);
    simMs = 0;
    if (mode === "menu") readInput(rawDt);
    effects.update(rawDt, renderCar, false, selectedSpec);
    fillWheelSamples(wheelSamples, renderCar, selectedSpec);
    tireFx.update(rawDt, renderCar, wheelSamples, undefined, { heightAt: tireHeightAt });
  }

  carView.update(renderCar, input.brake, true, rawDt);
  exhaustFx.update(rawDt, renderCar);
  const ghostSamples = recordsFor(selectedSpec.id).ghost;
  const ghostSample = mode === "playing" && runMode !== "free"
    ? sampleGhost(ghostSamples, lapTracker.state.lapTime) : null;
  if (ghostSample) {
    const ghostState = cloneCarState(renderCar);
    ghostState.x = ghostSample.x;
    ghostState.y = ghostSample.y;
    ghostState.z = ghostSample.z;
    ghostState.yaw = ghostSample.yaw;
    ghostState.steerAngle = ghostSample.steer;
    const ghostPose = sampleGroundPose(
      ghostState.x, ghostState.z, ghostState.yaw, selectedSpec, car.stationIndex);
    ghostState.y = ghostPose.y;
    ghostState.groundPitch = ghostPose.pitch;
    ghostState.groundRoll = ghostPose.roll;
    ghostState.wheelGround = ghostPose.wheelGround;
    ghostState.wheelSpin = renderCar.wheelSpin;
    ghostState.suspension = [0, 0, 0, 0];
    ghostView.update(ghostState, 0, true, rawDt);
  } else {
    ghostView.update(renderCar, 0, false, rawDt);
  }

  updateCamera(rawDt);
  world.update(elapsed, new THREE.Vector3(renderCar.x, renderCar.y, renderCar.z), camera);
  if (hudTimer <= 0) { updateHud(true); hudTimer = 0.1; }
  else updateHud(false);
  if (minimapTimer <= 0 && mode !== "menu") {
    drawMinimap(ghostSample);
    minimapTimer = 0.12;
  }

  const renderStart = performance.now();
  renderer.info.autoReset = false;
  renderer.info.reset();
  updateReflectionProbe(elapsed);
  // Shadow budget: static scenery dominates casters, car contact is
  // carried by blob shadow, so alternate-frame shadow refresh halves
  // shadow submission with no readable lag at 60 FPS.
  renderer.shadowMap.needsUpdate = frameCount % 2 === 0 || mode !== "playing";
  if (renderer.shadowMap.needsUpdate) {
    document.body.dataset.arcaShadowUpdates =
      String(Number(document.body.dataset.arcaShadowUpdates ?? 0) + 1);
  }
  if (postEnabled) composer.render();
  else renderer.render(scene, camera);
  renderer.info.autoReset = true;
  document.body.dataset.arcaFrame = String(frameCount);
  document.body.dataset.arcaDrawCalls = String(renderer.info.render.calls);
  document.body.dataset.arcaTriangles = String(renderer.info.render.triangles);
  document.body.dataset.arcaRenderWidth = String(renderer.domElement.width);
  document.body.dataset.arcaRenderHeight = String(renderer.domElement.height);
  document.body.dataset.arcaQuality = quality;
  document.body.dataset.arcaCar = selectedSpec.id;
  document.body.dataset.arcaView = params.get("view") ?? "";
  const wheelDiag = carView.wheelDiagnostics();
  document.body.dataset.arcaWheelAuthored = wheelDiag.authored ? "1" : "0";
  document.body.dataset.arcaWheelSpin = wheelDiag.wheels.map((w) => w.spin.toFixed(4)).join(",");
  document.body.dataset.arcaWheelSteer = wheelDiag.wheels.map((w) => w.steer.toFixed(4)).join(",");
  renderMs = renderMs * 0.85 + (performance.now() - renderStart) * 0.15;
  if (shotMode && loadingDone && authoredReady) {
    shotFramesAfterReady++;
    if (shotFramesAfterReady >= 4) {
      document.body.dataset.arcaShotReady = "1";
      document.body.dataset.arcaShotReadyMs =
        String(Math.round(performance.now() - shotStartedAt));
      document.body.dataset.arcaShotTimedOut = authoredLoaded ? "0" : "1";
    }
  }
  updatePerf();
  if (firstFrame) {
    firstFrame = false;
    if (params.get("timing") === "1") console.info(`[arca-timing] first frame render ${Math.round(performance.now() - renderStart)}ms draws ${renderer.info.render.calls} tris ${renderer.info.render.triangles}`);
    document.body.dataset.arcaReady = "1";
    document.body.dataset.arcaFirstFrameMs =
      String(Math.round(performance.now() - loadingStartedAt));
    document.body.dataset.arcaVersion = VERSION;
    publishStartupTimeline("first-frame");
  }
}

requestAnimationFrame(frame);
