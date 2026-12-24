import * as THREE from "three";
import "./style.css";
import { SynthAudio } from "./audio.js";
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
  formatTime,
  sampleGhost,
  type GhostSample
} from "./sim/race.js";
import { TRACK_LENGTH, TRACK_SAMPLES, sampleAtDistance } from "./sim/track.js";
import { CarView, Effects } from "./render/carView.js";
import { World } from "./render/world.js";

const VERSION = "0.1.0";
const params = new URLSearchParams(window.location.search);
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

const canvas = $("game") as HTMLCanvasElement;
const hud = $("hud");
const menu = $("menu");
const pausePanel = $("pause");
const touchControls = $("touch-controls");
const qualitySelect = $("quality-select") as HTMLSelectElement;
const pauseQualitySelect = $("pause-quality-select") as HTMLSelectElement;
const perfPanel = $("perf");
const centerMessage = $("center-message");
const toast = $("toast");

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
renderer.toneMappingExposure = 1.08;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0xa9c8cf);
const camera = new THREE.PerspectiveCamera(64, 1, 0.1, 2400);
const world = new World(QUALITY_PROFILES[quality]);
scene.fog = world.group.userData.fog as THREE.Fog;
scene.add(world.group);

const carView = new CarView(false);
const ghostView = new CarView(true);
scene.add(carView.group, carView.blobShadow, ghostView.group, ghostView.blobShadow);
const effects = new Effects();
scene.add(effects.group);

let car = createCarState();
let previousCar = cloneCarState(car);
let renderCar = cloneCarState(car);
const audio = new SynthAudio();
audio.muted = localStorage.getItem("arca-sport-muted") === "1";

const storedBestRaw = Number(localStorage.getItem("arca-sport-best-lap"));
const storedBest = Number.isFinite(storedBestRaw) && storedBestRaw > 20 ? storedBestRaw : null;
const lapTracker = new LapTracker(storedBest);
const driftTracker = new DriftTracker();
const ghostRecorder = new GhostRecorder();
let bestGhost: GhostSample[] = loadGhost();

type Mode = "menu" | "playing" | "paused";
let mode: Mode = "menu";
let cameraMode = 0;
let accumulator = 0;
let elapsed = 0;
let toastTimer = 0;
let centerTimer = 0;
let contactCooldown = 0;
let shake = 0;
let hudTimer = 0;
let minimapTimer = 0;
let simMs = 0;
let overlay = params.get("overlay") === "1";
const governor = new RenderGovernor();
const frameTimes: number[] = [];

const keys = new Set<string>();
const touch = { left: false, right: false, throttle: false, brake: false, handbrake: false, nitro: false };
let keyboardSteer = 0;
const isTouchDevice = params.get("touch") === "1" || window.matchMedia("(pointer: coarse)").matches;

function loadGhost(): GhostSample[] {
  try {
    const raw = localStorage.getItem("arca-sport-best-ghost");
    if (!raw) return [];
    const parsed = JSON.parse(raw) as GhostSample[];
    if (!Array.isArray(parsed) || parsed.length < 10 || parsed.length > 4000) return [];
    return parsed.filter((sample) =>
      Number.isFinite(sample.t) && Number.isFinite(sample.x) && Number.isFinite(sample.y) &&
      Number.isFinite(sample.z) && Number.isFinite(sample.yaw)
    );
  } catch {
    return [];
  }
}

function applyQuality(next: QualityName, persist = true): void {
  quality = next;
  qualitySelect.value = next;
  pauseQualitySelect.value = next;
  if (persist) localStorage.setItem("arca-sport-quality", next);
  const profile = QUALITY_PROFILES[next];
  world.setQuality(profile);
  effects.setParticleScale(profile.particleScale);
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
applyQuality(quality, false);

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

function resetRun(): void {
  car = createCarState();
  previousCar = cloneCarState(car);
  renderCar = cloneCarState(car);
  lapTracker.reset(storedBest);
  driftTracker.reset();
  ghostRecorder.reset();
  accumulator = 0;
  shake = 0;
  snapCameraBehindCar();
  updateHud(true);
}

async function startGame(): Promise<void> {
  await audio.start();
  audio.setMuted(audio.muted);
  audio.uiClick();
  resetRun();
  mode = "playing";
  menu.classList.add("hidden");
  pausePanel.classList.add("hidden");
  hud.classList.remove("hidden");
  touchControls.classList.toggle("hidden", !isTouchDevice);
  showCenter("GO", 1.1);
}

function pauseGame(): void {
  if (mode !== "playing") return;
  mode = "paused";
  pausePanel.classList.remove("hidden");
  touchControls.classList.add("hidden");
  audio.update(car, 0, false);
}

function resumeGame(): void {
  if (mode !== "paused") return;
  mode = "playing";
  pausePanel.classList.add("hidden");
  touchControls.classList.toggle("hidden", !isTouchDevice);
  void audio.start();
}

function returnToMenu(): void {
  mode = "menu";
  resetRun();
  pausePanel.classList.add("hidden");
  hud.classList.add("hidden");
  touchControls.classList.add("hidden");
  menu.classList.remove("hidden");
  audio.update(car, 0, false);
}

function recoverCar(): void {
  if (mode !== "playing") return;
  const sectorStart = Math.floor((car.station / TRACK_LENGTH) * 3) / 3;
  resetCarToStation(car, TRACK_LENGTH * sectorStart);
  previousCar = cloneCarState(car);
  renderCar = cloneCarState(car);
  accumulator = 0;
  showToast("Recovered to sector start");
}

function readInput(dt: number): CarInput {
  const left = keys.has("KeyA") || keys.has("ArrowLeft") || touch.left;
  const right = keys.has("KeyD") || keys.has("ArrowRight") || touch.right;
  const keyboardTarget = (right ? 1 : 0) - (left ? 1 : 0);
  const steerRate = keyboardTarget === 0 ? 9 : 6.5;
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
    if (Math.abs(axis) > 0.08) steer = THREE.MathUtils.clamp(axis * 1.12, -1, 1);
    throttle = Math.max(throttle, pad.buttons[7]?.value ?? 0);
    brake = Math.max(brake, pad.buttons[6]?.value ?? 0);
    handbrake ||= Boolean(pad.buttons[0]?.pressed);
    nitro ||= Boolean(pad.buttons[5]?.pressed);
    break;
  }

  return { steer, throttle, brake, handbrake, nitro };
}

window.addEventListener("keydown", (event) => {
  if (["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Space"].includes(event.code)) event.preventDefault();
  if (event.repeat) return;
  keys.add(event.code);
  if (event.code === "Enter" && mode === "menu") void startGame();
  if ((event.code === "Escape" || event.code === "KeyP")) {
    if (mode === "playing") pauseGame();
    else if (mode === "paused") resumeGame();
  }
  if (mode !== "playing") return;
  if (event.code === "KeyR") {
    if (event.shiftKey) {
      resetRun();
      showCenter("RESTART", 1);
    } else recoverCar();
  }
  if (event.code === "KeyC") {
    cameraMode = (cameraMode + 1) % 3;
    showToast(cameraMode === 0 ? "Chase camera" : cameraMode === 1 ? "Hood camera" : "Far chase camera", 1.2);
  }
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
$("restart-button").addEventListener("click", () => {
  resetRun();
  resumeGame();
  showCenter("RESTART", 1);
});
$("menu-button").addEventListener("click", returnToMenu);
$("pause-button").addEventListener("click", pauseGame);
$("overlay-button").addEventListener("click", () => {
  overlay = !overlay;
  perfPanel.classList.toggle("hidden", !overlay);
  showToast(overlay ? "Performance overlay on" : "Performance overlay off", 1.4);
});
qualitySelect.addEventListener("change", () => applyQuality(qualitySelect.value as QualityName));
pauseQualitySelect.addEventListener("change", () => applyQuality(pauseQualitySelect.value as QualityName));
perfPanel.classList.toggle("hidden", !overlay);

function percentile(values: number[], p: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * p))];
}

function updatePerf(frameMs: number): void {
  if (!overlay) return;
  const info = renderer.info.render;
  const fps = frameMs > 0 ? 1000 / Math.max(1, percentile(frameTimes, 0.5)) : 0;
  perfPanel.textContent =
    `${quality.toUpperCase()} · ${fps.toFixed(0)} FPS · frame p50 ${percentile(frameTimes, 0.5).toFixed(1)} ms · p95 ${percentile(frameTimes, 0.95).toFixed(1)} · p99 ${percentile(frameTimes, 0.99).toFixed(1)}\n` +
    `sim ${simMs.toFixed(2)} ms · draw ${info.calls} · triangles ${Math.round(info.triangles / 1000)}k · render ${canvas.width}x${canvas.height} · governor ${governor.scale.toFixed(2)}`;
}

const minimap = $("minimap") as HTMLCanvasElement;
const minimapCtx = minimap.getContext("2d");
const trackBounds = TRACK_SAMPLES.reduce(
  (bounds, sample) => ({
    minX: Math.min(bounds.minX, sample.x),
    maxX: Math.max(bounds.maxX, sample.x),
    minZ: Math.min(bounds.minZ, sample.z),
    maxZ: Math.max(bounds.maxZ, sample.z)
  }),
  { minX: Infinity, maxX: -Infinity, minZ: Infinity, maxZ: -Infinity }
);

function mapPoint(x: number, z: number): [number, number] {
  const pad = 14;
  const width = minimap.width - pad * 2;
  const height = minimap.height - pad * 2;
  return [
    pad + ((x - trackBounds.minX) / (trackBounds.maxX - trackBounds.minX)) * width,
    pad + ((z - trackBounds.minZ) / (trackBounds.maxZ - trackBounds.minZ)) * height
  ];
}

function drawMinimap(ghost: GhostSample | null): void {
  if (!minimapCtx) return;
  const ctx = minimapCtx;
  ctx.clearRect(0, 0, minimap.width, minimap.height);
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  ctx.beginPath();
  TRACK_SAMPLES.forEach((sample, index) => {
    if (index % 12 !== 0) return;
    const [x, y] = mapPoint(sample.x, sample.z);
    if (index === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.closePath();
  ctx.strokeStyle = "rgba(244,241,230,0.28)";
  ctx.lineWidth = 7;
  ctx.stroke();
  ctx.strokeStyle = "#f4f1e6";
  ctx.lineWidth = 2.4;
  ctx.stroke();
  const start = TRACK_SAMPLES[0];
  const [sx, sy] = mapPoint(start.x, start.z);
  ctx.fillStyle = "#ffb454";
  ctx.fillRect(sx - 4, sy - 4, 8, 8);
  if (ghost) {
    const [gx, gy] = mapPoint(ghost.x, ghost.z);
    ctx.fillStyle = "#8ed8ff";
    ctx.beginPath();
    ctx.arc(gx, gy, 4, 0, Math.PI * 2);
    ctx.fill();
  }
  const [cx, cy] = mapPoint(renderCar.x, renderCar.z);
  ctx.fillStyle = "#ff6b3d";
  ctx.strokeStyle = "#fff";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(cx, cy, 5.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
}

function updateHud(force = false): void {
  const speedKmh = Math.round(Math.abs(renderCar.forwardSpeed) * 3.6);
  $("speed-value").textContent = String(speedKmh);
  $("rpm-bar").style.width = `${THREE.MathUtils.clamp((renderCar.rpm - 1000) / 6800, 0.04, 1) * 100}%`;
  if (!force && hudTimer > 0) return;
  const lap = lapTracker.state;
  const drift = driftTracker.state;
  $("lap-line").textContent = `Lap ${lap.lap} · Sector ${lap.sector}${lap.wrongWay ? " · WRONG WAY" : ""}`;
  $("lap-time").textContent = formatTime(lap.lapTime);
  $("best-line").textContent = `Best ${formatTime(lap.bestLap)}${lap.lastLap ? ` · Last ${formatTime(lap.lastLap)}` : ""}`;
  const sectorText = [0, 1, 2].map((index) => {
    const value = lap.sectorTimes[index] ?? lap.bestSectors[index];
    return `S${index + 1} ${value ? formatTime(value) : "--"}`;
  }).join(" · ");
  $("sector-line").textContent = sectorText;
  $("drift-score").textContent = Math.round(drift.score).toLocaleString("en-US");
  $("drift-combo").textContent = drift.active
    ? `DRIFT x${drift.combo.toFixed(1)} · ${Math.round(drift.currentDistance)} m`
    : `Combo x${drift.combo.toFixed(1)}`;
  $("surface-line").textContent = renderCar.surface[0].toUpperCase() + renderCar.surface.slice(1);
  $("gear").textContent = renderCar.gear === -1 ? "R" : String(renderCar.gear);
  const nitro = $("nitro");
  if (renderCar.nitroActive) {
    nitro.textContent = "NITRO";
    nitro.classList.remove("cooldown");
  } else if (renderCar.nitroCooldown > 0) {
    nitro.textContent = `NITRO ${renderCar.nitroCooldown.toFixed(1)}`;
    nitro.classList.add("cooldown");
  } else {
    nitro.textContent = "NITRO READY";
    nitro.classList.remove("cooldown");
  }
}

const cameraPosition = new THREE.Vector3(-233, 8.5, 186);
const cameraTarget = new THREE.Vector3(-216, 4.2, 194);
const desiredCamera = new THREE.Vector3();
const desiredTarget = new THREE.Vector3();

function snapCameraBehindCar(): void {
  const fx = Math.cos(renderCar.yaw);
  const fz = Math.sin(renderCar.yaw);
  cameraPosition.set(renderCar.x - fx * 9.2, renderCar.y + 3.25, renderCar.z - fz * 9.2);
  cameraTarget.set(renderCar.x + fx * 8, renderCar.y + 1.1, renderCar.z + fz * 8);
}

function updateCamera(dt: number): void {
  const speed = Math.hypot(renderCar.forwardSpeed, renderCar.sideSpeed);
  if (mode === "menu") {
    const angle = renderCar.yaw + 2.48 + Math.sin(elapsed * 0.16) * 0.20;
    desiredCamera.set(
      renderCar.x + Math.cos(angle) * 16.5,
      renderCar.y + 5.1 + Math.sin(elapsed * 0.21) * 0.7,
      renderCar.z + Math.sin(angle) * 16.5
    );
    const rx = -Math.sin(renderCar.yaw);
    const rz = Math.cos(renderCar.yaw);
    desiredTarget.set(
      renderCar.x + Math.cos(renderCar.yaw) * 5 - rx * 5.5,
      renderCar.y + 1.15,
      renderCar.z + Math.sin(renderCar.yaw) * 5 - rz * 5.5
    );
    camera.fov = THREE.MathUtils.lerp(camera.fov, 56, 1 - Math.exp(-dt * 2));
  } else if (cameraMode === 1) {
    const fx = Math.cos(renderCar.yaw);
    const fz = Math.sin(renderCar.yaw);
    desiredCamera.set(renderCar.x + fx * 0.35, renderCar.y + 1.22, renderCar.z + fz * 0.35);
    desiredTarget.set(renderCar.x + fx * 34, renderCar.y + 0.75, renderCar.z + fz * 34);
    cameraPosition.copy(desiredCamera);
    cameraTarget.copy(desiredTarget);
    camera.fov = THREE.MathUtils.lerp(camera.fov, 68 + Math.min(8, speed * 0.16), 1 - Math.exp(-dt * 4));
  } else {
    const velocityAngle = speed > 4 ? Math.atan2(car.vz, car.vx) : renderCar.yaw;
    let angleDelta = velocityAngle - renderCar.yaw;
    while (angleDelta > Math.PI) angleDelta -= Math.PI * 2;
    while (angleDelta < -Math.PI) angleDelta += Math.PI * 2;
    const followAngle = renderCar.yaw + THREE.MathUtils.clamp(angleDelta, -0.72, 0.72) * 0.58;
    const distance = (cameraMode === 2 ? 13.5 : 9.2) + Math.min(4.2, speed * 0.075);
    const height = (cameraMode === 2 ? 5.4 : 3.25) + Math.min(1.1, speed * 0.018);
    desiredCamera.set(
      renderCar.x - Math.cos(followAngle) * distance,
      renderCar.y + height,
      renderCar.z - Math.sin(followAngle) * distance
    );
    const lookAhead = 7 + Math.min(18, speed * 0.42);
    desiredTarget.set(
      renderCar.x + Math.cos(followAngle) * lookAhead,
      renderCar.y + 1.15,
      renderCar.z + Math.sin(followAngle) * lookAhead
    );
    const targetFov = 62 + Math.min(11, speed * 0.20) + (renderCar.nitroActive ? 3 : 0);
    camera.fov = THREE.MathUtils.lerp(camera.fov, targetFov, 1 - Math.exp(-dt * 3.2));
  }

  if (cameraMode !== 1 || mode === "menu") {
    const positionBlend = 1 - Math.exp(-dt * (mode === "menu" ? 3.2 : 5.2));
    const targetBlend = 1 - Math.exp(-dt * (mode === "menu" ? 4.2 : 7.5));
    cameraPosition.lerp(desiredCamera, positionBlend);
    cameraTarget.lerp(desiredTarget, targetBlend);
  }
  shake = Math.max(0, shake - dt * 2.8);
  const shakeAmount = shake * shake * 0.16;
  camera.position.copy(cameraPosition);
  camera.position.x += (Math.random() - 0.5) * shakeAmount;
  camera.position.y += (Math.random() - 0.5) * shakeAmount;
  camera.lookAt(cameraTarget);
  camera.updateProjectionMatrix();
}

function handleFinishedLap(): void {
  const lap = lapTracker.state;
  if (!lap.finishedLap || lap.lastLap === null) return;
  const isBest = lap.bestLap !== null && Math.abs(lap.lastLap - lap.bestLap) < 0.0005;
  showCenter(isBest ? `BEST ${formatTime(lap.lastLap)}` : `LAP ${formatTime(lap.lastLap)}`, 2.4);
  if (isBest && ghostRecorder.samples.length > 20) {
    bestGhost = [...ghostRecorder.samples];
    localStorage.setItem("arca-sport-best-lap", String(lap.lastLap));
    try {
      localStorage.setItem("arca-sport-best-ghost", JSON.stringify(bestGhost));
    } catch {
      showToast("Best lap saved. Ghost was too large for local storage.", 3);
    }
  }
  ghostRecorder.reset();
  driftTracker.newLap();
}

function placeStagingView(): void {
  const view = params.get("view");
  if (!view) return;
  const fraction = view === "hairpin" ? 0.605 : view === "drift" ? 0.52 : view === "bridge" ? 0.205 : 0;
  resetCarToStation(car, TRACK_LENGTH * fraction);
  const sample = sampleAtDistance(TRACK_LENGTH * fraction);
  if (view === "drift") {
    car.yaw = sample.heading + 0.42;
    car.vx = Math.cos(sample.heading) * 24;
    car.vz = Math.sin(sample.heading) * 24;
    car.forwardSpeed = 21;
    car.sideSpeed = -11;
    car.skid = 0.82;
    car.steerAngle = -0.42;
  }
  previousCar = cloneCarState(car);
  renderCar = cloneCarState(car);
  cameraPosition.set(car.x - Math.cos(sample.heading) * 15, car.y + 6.5, car.z - Math.sin(sample.heading) * 15);
  cameraTarget.set(car.x + Math.cos(sample.heading) * 22, car.y + 1.4, car.z + Math.sin(sample.heading) * 22);
}

placeStagingView();
if (params.get("autostart") === "1") {
  mode = "playing";
  if (!params.get("view")) snapCameraBehindCar();
  menu.classList.add("hidden");
  hud.classList.remove("hidden");
  touchControls.classList.toggle("hidden", !isTouchDevice);
}
updateHud(true);
drawMinimap(null);

let lastTime = performance.now();
let firstFrame = true;

function frame(now: number): void {
  requestAnimationFrame(frame);
  const rawDt = Math.min(0.1, Math.max(0.0001, (now - lastTime) / 1000));
  lastTime = now;
  const frameMs = rawDt * 1000;
  frameTimes.push(frameMs);
  if (frameTimes.length > 240) frameTimes.shift();
  elapsed += rawDt;
  hudTimer -= rawDt;
  minimapTimer -= rawDt;
  contactCooldown = Math.max(0, contactCooldown - rawDt);
  if (toastTimer > 0) {
    toastTimer -= rawDt;
    if (toastTimer <= 0) toast.classList.add("hidden");
  }
  if (centerTimer > 0) {
    centerTimer -= rawDt;
    if (centerTimer <= 0) centerMessage.classList.add("hidden");
  }

  let input: CarInput = { steer: 0, throttle: 0, brake: 0, handbrake: false, nitro: false };
  const still = params.get("still") === "1";
  if (mode === "playing" && !still) {
    input = readInput(rawDt);
    accumulator += rawDt;
    const simStart = performance.now();
    let steps = 0;
    let steppedDt = 0;
    while (accumulator >= SIM_STEP && steps < 14) {
      previousCar = cloneCarState(car);
      stepCar(car, input, SIM_STEP);
      accumulator -= SIM_STEP;
      steppedDt += SIM_STEP;
      steps++;
      if (car.contact && contactCooldown <= 0) {
        shake = Math.min(1, 0.25 + car.contactSpeed * 0.08);
        contactCooldown = 0.35;
        if (car.contactSpeed > 5) showToast("Barrier contact. Combo reset.", 1.4);
      }
    }
    if (steps >= 14) accumulator = 0;
    simMs = performance.now() - simStart;
    const alpha = THREE.MathUtils.clamp(accumulator / SIM_STEP, 0, 1);
    renderCar = interpolateCar(previousCar, car, alpha);

    const speed = Math.hypot(car.forwardSpeed, car.sideSpeed);
    lapTracker.update(steppedDt, car.station, speed, input.throttle);
    driftTracker.update(steppedDt, speed, car.slipAngle, car.station, car.contact);
    if (lapTracker.state.running) {
      ghostRecorder.record(steppedDt, {
        t: lapTracker.state.lapTime,
        x: car.x,
        y: car.y,
        z: car.z,
        yaw: car.yaw,
        steer: car.steerAngle
      });
    }
    handleFinishedLap();
    if (lapTracker.state.wrongWay) showCenter("WRONG WAY", 0.25);
    effects.update(rawDt, renderCar, input.handbrake);
    audio.update(renderCar, input.throttle, true);
    if (governor.update(frameMs, rawDt)) resize();
  } else {
    renderCar = cloneCarState(car);
    simMs = 0;
    if (mode === "menu") {
      car.wheelSpin += rawDt * 0.15;
      renderCar = cloneCarState(car);
    }
  }

  carView.update(renderCar, input.brake, true);
  const ghostSample = mode === "playing" ? sampleGhost(bestGhost, lapTracker.state.lapTime) : null;
  if (ghostSample) {
    const ghostState = cloneCarState(renderCar);
    ghostState.x = ghostSample.x;
    ghostState.y = ghostSample.y;
    ghostState.z = ghostSample.z;
    ghostState.yaw = ghostSample.yaw;
    ghostState.steerAngle = ghostSample.steer;
    ghostState.wheelSpin = renderCar.wheelSpin;
    ghostState.suspension = [0, 0, 0, 0];
    ghostView.update(ghostState, 0, true);
  } else {
    ghostView.update(renderCar, 0, false);
  }

  updateCamera(rawDt);
  world.update(elapsed, new THREE.Vector3(renderCar.x, renderCar.y, renderCar.z));
  if (hudTimer <= 0) {
    updateHud(true);
    hudTimer = 0.1;
  } else {
    updateHud(false);
  }
  if (minimapTimer <= 0 && mode !== "menu") {
    drawMinimap(ghostSample);
    minimapTimer = 0.12;
  }

  renderer.render(scene, camera);
  updatePerf(frameMs);
  if (firstFrame) {
    firstFrame = false;
    document.body.dataset.arcaReady = "1";
    document.body.dataset.arcaVersion = VERSION;
  }
}

requestAnimationFrame(frame);
