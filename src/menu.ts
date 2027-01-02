// Light menu shell. First open must not load the 3D world, authored
// models, texture packs, or audio graph: Chrome lagged on the brutal
// upfront load. This shell paints the menu over a scene capture image
// and only dynamic imports the game chunk when Drive is pressed. The
// loading bar then stays up until the game reports truly ready.
import "./style.css";
import { AVAILABLE_CAR_SPECS, CAR_SPECS, getCarSpec, isFrozenCarId, migrateCarId, type CarId } from "./sim/cars.js";
import { bindVolumeSliders } from "./volumes.js";

export interface DriveIntent {
  car: CarId;
  color: number;
  mode: string;
  sector: number;
  quality: string;
}

declare global {
  interface Window {
    __arcaIntent?: DriveIntent;
    __arcaGameBooted?: boolean;
  }
}

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const params = new URLSearchParams(window.location.search);
document.body.classList.add("shell-menu");
document.body.dataset.arcaShell = "menu";
document.body.dataset.arcaMenuInteractiveMs = String(Math.round(performance.now()));

// Staging views and autostart skip the shell and boot the game chunk
// directly, so capture routes keep working exactly as before.
const staging = params.get("view") || params.get("autostart") === "1" || params.get("shot") === "1";

let selected = getCarSpec(migrateCarId(params.get("car") ?? localStorage.getItem("arca-sport-car")));
let colorIndex = Math.max(0, Math.min(selected.colors.length - 1,
  Number(params.get("color") ?? localStorage.getItem(`arca-sport-color-${selected.id}`) ??
    (selected.id === "kaze-gt" ? 1 : 0)) || 0));
let runMode = ["time", "drift", "free", "practice"].includes(params.get("mode") ?? "")
  ? (params.get("mode") as string) : "time";
let practiceSector = Math.max(0, Math.min(2, Number(params.get("sector") ?? 0) || 0));

function statBar(label: string, valueText: string, fraction: number): string {
  const pct = Math.max(3, Math.min(100, fraction * 100));
  return `<div class="stat"><div class="stat-head"><span>${label}</span><b>${valueText}</b></div>` +
    `<div class="stat-track"><div class="stat-fill" style="width:${pct.toFixed(0)}%"></div></div></div>`;
}

function refreshShellGarage(): void {
  const spec = selected;
  $("car-class").textContent = spec.classLabel;
  $("car-name").textContent = spec.name;
  $("car-engine").textContent =
    `${spec.engineLabel} · ${spec.drivetrainLabel} · ${spec.weightKg.toLocaleString("en-US")} kg`;
  $("car-cards").innerHTML = CAR_SPECS.map((entry) => isFrozenCarId(entry.id)
    ? `<button type="button" class="car-card frozen" disabled aria-disabled="true">` +
      `<b>${entry.name}</b><span>Coming later</span></button>`
    : `<button type="button" class="car-card${entry.id === spec.id ? " active" : ""}" data-car="${entry.id}" role="tab" aria-selected="${entry.id === spec.id}">` +
      `<b>${entry.name}</b><span>AWD · ${entry.powerHp} hp</span></button>`
  ).join("");
  for (const button of $("car-cards").querySelectorAll<HTMLButtonElement>("[data-car]")) {
    button.addEventListener("click", () => {
      if (window.__arcaGameBooted) return;
      selected = getCarSpec(button.dataset.car as CarId);
      localStorage.setItem("arca-sport-car", selected.id);
      colorIndex = Math.max(0, Math.min(selected.colors.length - 1,
        Number(localStorage.getItem(`arca-sport-color-${selected.id}`) ?? (selected.id === "kaze-gt" ? 1 : 0)) || 0));
      refreshShellGarage();
    });
  }
  $("color-row").innerHTML = `<span class="color-label">PAINT</span>` + spec.colors.map((color, index) =>
    `<button type="button" class="swatch${index === colorIndex ? " active" : ""}" data-color="${index}" ` +
    `title="${color.name}" aria-label="${color.name}" style="background:#${color.hex.toString(16).padStart(6, "0")}"></button>`
  ).join("");
  for (const button of $("color-row").querySelectorAll<HTMLButtonElement>("[data-color]")) {
    button.addEventListener("click", () => {
      if (window.__arcaGameBooted) return;
      colorIndex = Number(button.dataset.color);
      localStorage.setItem(`arca-sport-color-${selected.id}`, String(colorIndex));
      refreshShellGarage();
    });
  }
  $("stat-grid").innerHTML =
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
  $("garage-best").textContent = "Assets load after Drive. The menu stays light.";
  $("mute-button").textContent =
    localStorage.getItem("arca-sport-muted") === "1" ? "Sound off" : "Sound on";
}

async function bootGame(intent: DriveIntent | null): Promise<void> {
  if (window.__arcaGameBooted) return;
  window.__arcaGameBooted = true;
  if (intent) window.__arcaIntent = intent;
  const loading = $("loading");
  const bar = $("loading-bar");
  const label = $("loading-label");
  loading.classList.remove("hidden");
  loading.setAttribute("aria-hidden", "false");
  bar.style.width = "2%";
  label.textContent = "Loading game engine";
  document.body.dataset.arcaDrivePressedMs = String(Math.round(performance.now()));
  try {
    await import("./main.js");
    document.body.dataset.arcaEngineLoadedMs = String(Math.round(performance.now()));
  } catch (error) {
    label.textContent = "Loading failed. Check connection and retry.";
    document.body.dataset.arcaLoadingPhase = "failed";
    $("loading-ready").classList.add("hidden");
    const retry = $("loading-retry") as HTMLButtonElement;
    retry.disabled = false;
    retry.classList.remove("hidden");
    retry.addEventListener("click", () => window.location.reload(), { once: true });
    console.error(error);
  }
}

if (!staging) {
  const qualitySelect = $("quality-select") as HTMLSelectElement;
  const stored = localStorage.getItem("arca-sport-quality");
  qualitySelect.value = ["low", "medium", "high", "ultra"].includes(stored ?? "")
    ? (stored as string)
    : window.matchMedia("(pointer: coarse)").matches ? "low" : "high";
  refreshShellGarage();
  bindVolumeSliders();
  const cycle = (step: number) => {
    if (window.__arcaGameBooted) return;
    const index = AVAILABLE_CAR_SPECS.findIndex((entry) => entry.id === selected.id);
    selected = AVAILABLE_CAR_SPECS[
      (index + step + AVAILABLE_CAR_SPECS.length) % AVAILABLE_CAR_SPECS.length];
    localStorage.setItem("arca-sport-car", selected.id);
    colorIndex = Math.max(0, Math.min(selected.colors.length - 1,
      Number(localStorage.getItem(`arca-sport-color-${selected.id}`) ?? (selected.id === "kaze-gt" ? 1 : 0)) || 0));
    refreshShellGarage();
  };
  $("car-prev").addEventListener("click", () => cycle(-1));
  $("car-next").addEventListener("click", () => cycle(1));
  for (const button of document.querySelectorAll<HTMLButtonElement>("#mode-row [data-mode]")) {
    button.addEventListener("click", () => {
      if (window.__arcaGameBooted) return;
      runMode = button.dataset.mode as string;
      refreshShellGarage();
    });
  }
  for (const button of document.querySelectorAll<HTMLButtonElement>("#sector-row [data-sector]")) {
    button.addEventListener("click", () => {
      if (window.__arcaGameBooted) return;
      practiceSector = Number(button.dataset.sector);
      refreshShellGarage();
    });
  }
  $("mute-button").addEventListener("click", () => {
    if (window.__arcaGameBooted) return;
    const muted = localStorage.getItem("arca-sport-muted") === "1";
    localStorage.setItem("arca-sport-muted", muted ? "0" : "1");
    refreshShellGarage();
  });
  $("start-button").addEventListener("click", () => {
    if (window.__arcaGameBooted) return;
    void bootGame({
      car: selected.id,
      color: colorIndex,
      mode: runMode,
      sector: practiceSector,
      quality: qualitySelect.value
    });
  });
} else {
  void bootGame(null);
}
