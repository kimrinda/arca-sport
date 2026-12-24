import * as THREE from "three";
import "./style.css";
import { SynthAudio } from "./audio.js";
import { CAR_SPECS, getCarSpec, type CarId, type CarSpec } from "./sim/cars.js";
import {
  SIM_STEP,
  cloneCarState,
  createCarState,
  interpolateCar,
  resetCarToStation,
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

const VERSION = "0.3.0";
const params = new URLSearchParams(window.location.search);
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

const canvas = $("game") as HTMLCanvasElement;
const hud = $("hud");
const menu = $("menu");
const pausePanel = $("pause");
const resultsPanel = $("results");
const touchControls = $("touch-controls");
const qualitySelect = $("quality-select") as HTMLSelectElement;
const pauseQualitySelect = $("pause-quality-select") as HTMLSelectElement;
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
    if (raw) return JSON.parse(raw) as RecordsBook;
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
  const fromUrl = params.get("quality");
  if (fromUrl === "low" || fromUrl === "medium" || fromUrl === "high") return fromUrl;
  const stored = localStorage.getItem("arca-sport-quality");
  if (stored === "low" || stored === "medium" || stored === "high") return stored;
  return window.matchMedia("(pointer: coarse)").matches ? "medium" : "high";
}

let quality: QualityName = storedQuality();
qualitySelect.value = quality;
pauseQualitySelect.value = quality;

const renderer = new THREE.WebGLRenderer({
  canvas,
  antialias: true,
  alpha: false,
  powerPreference: "high-performance",
  stencil: false
});
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.0;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x9fc3cf);
const camera = new THREE.PerspectiveCamera(62, 1, 0.08, 3200);
const world = new World(QUALITY_PROFILES[quality]);
scene.fog = world.fog ?? (world.group.userData.fog as THREE.Fog);
if (world.environmentTexture) {
  scene.environment = world.environmentTexture;
  scene.environmentIntensity = 0.5;
}
scene.add(world.group);

let selectedSpec: CarSpec = getCarSpec(params.get("car") ?? "kaze-gt");
const storedColor = localStorage.getItem(`arca-sport-color-${selectedSpec.id}`);
let colorIndex = Math.max(0, Math.min(selectedSpec.colors.length - 1,
  Number(params.get("color") ?? storedColor ?? (selectedSpec.id === "kaze-gt" ? 2 : 0)) || 0));
let runMode: RunMode = (["time", "drift", "free", "practice"].includes(params.get("mode") ?? "")
  ? params.get("mode") as RunMode : "time");
let practiceSector = Math.max(0, Math.min(2, Number(params.get("sector") ?? 0) || 0));

const carView = new CarView(selectedSpec, selectedSpec.colors[colorIndex].hex, false);
const ghostView = new CarView(selectedSpec, 0x9fd8e8, true);
scene.add(carView.group, carView.blobShadow, ghostView.group, ghostView.blobShadow);
const effects = new Effects();
scene.add(effects.group);

let car = createCarState(selectedSpec);
let previousCar = cloneCarState(car);
let renderCar = cloneCarState(car);
const audio = new SynthAudio();
audio.setCar(selectedSpec);
audio.muted = localStorage.getItem("arca-sport-muted") === "1";

const lapTracker = new LapTracker(recordsFor(selectedSpec.id).bestLap);
const driftTracker = new DriftTracker();
const ghostRecorder = new GhostRecorder();
let inputFrames: CarInput[] = [];

let mode: AppMode = "menu";
let cameraMode = params.get("view") === "cockpit" ? 3 : 0;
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

const garageOrbit = { angle: 2.62, pitch: 0.15, distance: 5.65, dragging: false, lastX: 0, lastY: 0, idle: 0 };

function applyQuality(next: QualityName, persist = true): void {
  quality = next;
  qualitySelect.value = next;
  pauseQualitySelect.value = next;
  if (persist) localStorage.setItem("arca-sport-quality", next);
  const profile = QUALITY_PROFILES[next];
  world.setQuality(profile);
  carView.setDetailLevel(mode === "menu" ? 0 : next === "high" ? 0 : next === "medium" ? 1 : 2);
  ghostView.setDetailLevel(2);
  effects.setParticleScale(profile.particleScale);
  document.body.classList.toggle("post-low", profile.postTier === 0);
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
  carCards.innerHTML = CAR_SPECS.map((entry) =>
    `<button type="button" class="car-card${entry.id === spec.id ? " active" : ""}" data-car="${entry.id}" role="tab" aria-selected="${entry.id === spec.id}">` +
    `<b>${entry.name}</b><span>${entry.id === "kaze-gt" ? "AWD" : entry.id === "vulcano-v10" ? "MID RWD" : "RWD"} · ${entry.powerHp} hp</span></button>`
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
  selectedSpec = getCarSpec(id);
  localStorage.setItem("arca-sport-car", id);
  colorIndex = Math.max(0, Math.min(selectedSpec.colors.length - 1,
    Number(localStorage.getItem(`arca-sport-color-${id}`) ?? 0) || 0));
  carView.setCar(selectedSpec, selectedSpec.colors[colorIndex].hex);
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
  const index = CAR_SPECS.findIndex((entry) => entry.id === selectedSpec.id);
  selectCar(CAR_SPECS[(index + step + CAR_SPECS.length) % CAR_SPECS.length].id);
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
  garageOrbit.distance = THREE.MathUtils.clamp(garageOrbit.distance + Math.sign(event.deltaY) * 0.7, 5.4, 12);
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
  await audio.start();
  audio.setMuted(audio.muted);
  audio.uiClick();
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
  const steerRate = keyboardTarget === 0 ? 10 : 6.8;
  keyboardSteer += THREE.MathUtils.clamp(keyboardTarget - keyboardSteer, -steerRate * dt, steerRate * dt);

  let steer = keyboardSteer;
  let throttle = keys.has("KeyW") || keys.has("ArrowUp") || touch.throttle ? 1 : 0;
  let brake = keys.has("KeyS") || keys.has("ArrowDown") || touch.brake ? 1 : 0;
  let handbrake = keys.has("Space") || touch.handbrake;
  let nitro = keys.has("ShiftLeft") || keys.has("ShiftRight") || touch.nitro;

  const gamepads = navigator.getGamepads ? navigator.getGamepads() : [];
  for (const pad of gamepads) {
    if (!pad?.connected) continue;
    const axis = pad.axes[0] ?? 0;
    const shaped = Math.sign(axis) * Math.pow(Math.abs(axis), 1.25);
    if (Math.abs(axis) > 0.07) steer = THREE.MathUtils.clamp(shaped * 1.12, -1, 1);
    throttle = Math.max(throttle, pad.buttons[7]?.value ?? 0);
    brake = Math.max(brake, pad.buttons[6]?.value ?? 0);
    handbrake ||= Boolean(pad.buttons[0]?.pressed || pad.buttons[1]?.pressed);
    nitro ||= Boolean(pad.buttons[5]?.pressed);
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
    return;
  }
  if (event.code === "Escape" || event.code === "KeyP") {
    if (mode === "playing") pauseGame();
    else resumeGame();
    return;
  }
  if (mode !== "playing") return;
  if (event.code === "KeyR") {
    if (event.shiftKey) { resetRun(); showCenter("RESTART", 1); }
    else recoverCar();
  }
  if (event.code === "KeyC") cycleCamera();
  if (event.code === "KeyM") {
    audio.setMuted(!audio.muted);
    localStorage.setItem("arca-sport-muted", audio.muted ? "1" : "0");
    showToast(audio.muted ? "Audio muted" : "Audio on", 1.2);
  }
  if (event.code === "KeyO" || event.code === "F3") {
    overlay = !overlay;
    perfPanel.classList.toggle("hidden", !overlay);
  }
});
window.addEventListener("keyup", (event) => keys.delete(event.code));
window.addEventListener("blur", () => keys.clear());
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
$("resume-button").addEventListener("click", resumeGame);
$("restart-button").addEventListener("click", () => { resetRun(); resumeGame(); showCenter("RESTART", 1); });
$("camera-button").addEventListener("click", () => { cycleCamera(); resumeGame(); });
$("menu-button").addEventListener("click", returnToMenu);
$("pause-button").addEventListener("click", pauseGame);
$("results-continue").addEventListener("click", resumeGame);
$("results-retry").addEventListener("click", () => { resetRun(); resumeGame(); showCenter("RESTART", 1); });
$("results-garage").addEventListener("click", returnToMenu);
$("overlay-button").addEventListener("click", () => {
  overlay = !overlay;
  perfPanel.classList.toggle("hidden", !overlay);
  showToast(overlay ? "Performance overlay on" : "Performance overlay off", 1.4);
});
qualitySelect.addEventListener("change", () => applyQuality(qualitySelect.value as QualityName));
pauseQualitySelect.addEventListener("change", () => applyQuality(pauseQualitySelect.value as QualityName));
perfPanel.classList.toggle("hidden", !overlay);

/* HUD */
function percentile(values: number[], p: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * p))];
}
function updatePerf(): void {
  if (!overlay) return;
  const info = renderer.info.render;
  const fps = 1000 / Math.max(1, percentile(frameTimes, 0.5));
  perfPanel.textContent =
    `${quality.toUpperCase()} · ${fps.toFixed(0)} FPS · p50 ${percentile(frameTimes, 0.5).toFixed(1)} ms · p95 ${percentile(frameTimes, 0.95).toFixed(1)} · p99 ${percentile(frameTimes, 0.99).toFixed(1)}\n` +
    `sim ${simMs.toFixed(2)} ms · submit ${renderMs.toFixed(2)} ms · draw ${info.calls} · tri ${Math.round(info.triangles / 1000)}k · render ${canvas.width}x${canvas.height} · governor ${governor.scale.toFixed(2)}\n` +
    `${selectedSpec.name} · ${renderCar.surface} · ${Math.round(Math.hypot(renderCar.forwardSpeed, renderCar.sideSpeed) * 3.6)} km/h · slip ${(Math.abs(renderCar.slipAngle) * 57.3).toFixed(0)} deg`;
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

function snapCameraBehindCar(): void {
  const fx = Math.cos(renderCar.yaw);
  const fz = Math.sin(renderCar.yaw);
  cameraPosition.set(renderCar.x - fx * 7.6, renderCar.y + 2.55, renderCar.z - fz * 7.6);
  cameraTarget.set(renderCar.x + fx * 9, renderCar.y + 1.0, renderCar.z + fz * 9);
}

function updateCamera(dt: number): void {
  const speed = Math.hypot(renderCar.forwardSpeed, renderCar.sideSpeed);
  const fx = Math.cos(renderCar.yaw);
  const fz = Math.sin(renderCar.yaw);
  const rx = -fz;
  const rz = fx;
  let snap = false;

  if (mode === "menu") {
    garageOrbit.idle += dt;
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
    const shift = window.innerWidth > 1100 ? 1.15 : window.innerWidth > 760 ? 0.7 : 0;
    const camRightX = Math.sin(angle);
    const camRightZ = -Math.cos(angle);
    desiredTarget.set(
      renderCar.x + camRightX * shift,
      renderCar.y + 0.62,
      renderCar.z + camRightZ * shift
    );
    camera.fov = THREE.MathUtils.lerp(camera.fov, 50, 1 - Math.exp(-dt * 2.5));
  } else if (cameraMode === 2 || cameraMode === 3 || cameraMode === 4) {
    const cockpitEye: Record<string, [number, number]> = {
      "kaze-gt": [-0.52, 1.13], "alpen-rs": [-0.50, 1.13],
      "sakura-rz": [-0.64, 1.05], "vulcano-v10": [-0.06, 1.01]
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
    desiredTarget.set(
      renderCar.x + fx * 42 + rx * lookSide,
      renderCar.y + (cameraMode === 4 ? 0.55 : cameraMode === 3 ? 0.94 : 0.82),
      renderCar.z + fz * 42 + rz * lookSide
    );
    snap = true;
    const targetFov = (cameraMode === 3 ? 66 : 68) + Math.min(9, speed * 0.17) + (renderCar.nitroActive ? 3 : 0);
    camera.fov = THREE.MathUtils.lerp(camera.fov, targetFov, 1 - Math.exp(-dt * 4));
  } else {
    const velocityAngle = speed > 4 ? Math.atan2(car.vz, car.vx) : renderCar.yaw;
    let angleDelta = velocityAngle - renderCar.yaw;
    while (angleDelta > Math.PI) angleDelta -= Math.PI * 2;
    while (angleDelta < -Math.PI) angleDelta += Math.PI * 2;
    const followAngle = renderCar.yaw + THREE.MathUtils.clamp(angleDelta, -0.74, 0.74) * 0.60;
    const distance = (cameraMode === 1 ? 11.2 : 6.8) + Math.min(2.6, speed * 0.048);
    const height = (cameraMode === 1 ? 4.4 : 2.3) + Math.min(0.7, speed * 0.012);
    desiredCamera.set(
      renderCar.x - Math.cos(followAngle) * distance,
      renderCar.y + height,
      renderCar.z - Math.sin(followAngle) * distance
    );
    const lookAhead = 5.5 + Math.min(17, speed * 0.40);
    desiredTarget.set(
      renderCar.x + Math.cos(followAngle) * lookAhead,
      renderCar.y + 0.92,
      renderCar.z + Math.sin(followAngle) * lookAhead
    );
    const targetFov = 59 + Math.min(10, speed * 0.19) + (renderCar.nitroActive ? 3 : 0);
    camera.fov = THREE.MathUtils.lerp(camera.fov, targetFov, 1 - Math.exp(-dt * 3.2));
  }

  if (snap) {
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
    coast: 0.86, cockpit: 0.605, touch: 0.585, results: 0, garage: 0
  };
  const fraction = fractions[view] ?? 0;
  resetCarToStation(car, TRACK_LENGTH * fraction);
  const sample = sampleAtDistance(TRACK_LENGTH * fraction);
  if (view === "drift" || view === "hairpin" || view === "apex") {
    car.yaw = sample.heading + 0.46;
    car.vx = Math.cos(sample.heading) * 23;
    car.vz = Math.sin(sample.heading) * 23;
    car.forwardSpeed = 20;
    car.sideSpeed = -11;
    car.skid = 0.85;
    car.steerAngle = -0.44;
    driftTracker.state.score = 18450;
    driftTracker.state.combo = 2.5;
    driftTracker.state.active = true;
    driftTracker.state.currentDistance = 64;
  }
  previousCar = cloneCarState(car);
  renderCar = cloneCarState(car);
  const side = view === "spawn" || view === "harbor" ? 1 : -1;
  const back = view === "approach" || view === "exit" ? 8.4 : 7.4;
  const lateral = view === "approach" || view === "exit" ? 3.4 : 4.4;
  cameraPosition.set(
    car.x - Math.cos(sample.heading) * back + sample.nx * side * lateral,
    car.y + 2.85,
    car.z - Math.sin(sample.heading) * back + sample.nz * side * lateral
  );
  cameraTarget.set(
    car.x + Math.cos(sample.heading) * 15,
    car.y + 1.05,
    car.z + Math.sin(sample.heading) * 15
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
resetCarAtStart();
placeStagingView();
const stagingView = params.get("view");
if (params.get("autostart") === "1" || (stagingView && stagingView !== "garage" && stagingView !== "results")) {
  mode = "playing";
  document.body.classList.add("playing");
  menu.classList.add("hidden");
  hud.classList.remove("hidden");
  touchControls.classList.toggle("hidden", !isTouchDevice);
  carView.setViewMode(CAMERA_VIEWS[cameraMode]);
  if (!params.get("view")) snapCameraBehindCar();
}
updateHud(true);
drawMinimap(null);

let lastTime = performance.now();
let firstFrame = true;
let frameCount = 0;
const freezeFrames = params.get("freeze") === "1" ? 6 : Number.POSITIVE_INFINITY;

function frame(now: number): void {
  frameCount++;
  if (frameCount < freezeFrames) requestAnimationFrame(frame);
  const rawDt = Math.min(0.1, Math.max(0.0001, (now - lastTime) / 1000));
  lastTime = now;
  const frameMs = rawDt * 1000;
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
    audio.update(renderCar, input.throttle, mode === "playing", rawDt);
    if (governor.update(frameMs, rawDt)) resize();
  } else {
    renderCar = cloneCarState(car);
    simMs = 0;
    if (mode === "menu") readInput(rawDt);
    effects.update(rawDt, renderCar, false, selectedSpec);
  }

  carView.update(renderCar, input.brake, true, rawDt);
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
  renderer.render(scene, camera);
  if (frameCount % 20 === 0) {
    document.body.dataset.arcaDrawCalls = String(renderer.info.render.calls);
    document.body.dataset.arcaTriangles = String(renderer.info.render.triangles);
    document.body.dataset.arcaRenderWidth = String(renderer.domElement.width);
    document.body.dataset.arcaRenderHeight = String(renderer.domElement.height);
  }
  renderMs = renderMs * 0.85 + (performance.now() - renderStart) * 0.15;
  updatePerf();
  if (firstFrame) {
    firstFrame = false;
    document.body.dataset.arcaReady = "1";
    document.body.dataset.arcaVersion = VERSION;
  }
}

requestAnimationFrame(frame);
