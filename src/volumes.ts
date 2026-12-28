// Shared volume settings for the light menu shell and the game.
// Pure storage helpers only, so the shell can offer sliders without
// pulling the audio graph into the first load.
export interface AudioVolumes {
  master: number;
  engine: number;
  exhaust: number;
  tire: number;
  ambience: number;
}

export const DEFAULT_AUDIO_VOLUMES: AudioVolumes = {
  master: 0.95, engine: 1, exhaust: 1, tire: 1, ambience: 1
};

export const VOLUME_KEYS = ["master", "engine", "exhaust", "tire", "ambience"] as const;
export type VolumeKey = (typeof VOLUME_KEYS)[number];

const STORAGE_KEY = "arca-sport-volumes";

export function clampVolume(value: number): number {
  return Math.max(0, Math.min(1.5, Number.isFinite(value) ? value : 1));
}

export function loadVolumes(): AudioVolumes {
  const volumes = { ...DEFAULT_AUDIO_VOLUMES };
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return volumes;
    const parsed = JSON.parse(raw) as Partial<Record<VolumeKey, unknown>>;
    for (const key of VOLUME_KEYS) {
      if (typeof parsed[key] === "number") volumes[key] = clampVolume(parsed[key]);
    }
  } catch {
    // Storage can be unavailable in private contexts. Defaults stand.
  }
  return volumes;
}

export function saveVolumes(volumes: AudioVolumes): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(volumes));
  } catch {
    // See loadVolumes.
  }
}

// Wire every [data-volume] slider on the page to the stored volumes.
// Menu and pause sheets share the same markup, so both stay in sync.
// onChange lets the game apply levels to the live audio graph.
export function bindVolumeSliders(
  onChange?: (volumes: AudioVolumes) => void
): AudioVolumes {
  const volumes = loadVolumes();
  const sync = () => {
    for (const slider of document.querySelectorAll<HTMLInputElement>("[data-volume]")) {
      const key = slider.dataset.volume as VolumeKey;
      if (VOLUME_KEYS.includes(key)) slider.value = String(volumes[key]);
    }
    for (const label of document.querySelectorAll<HTMLElement>("[data-volume-value]")) {
      const key = label.dataset.volumeValue as VolumeKey;
      if (VOLUME_KEYS.includes(key)) {
        label.textContent = `${Math.round(volumes[key] * 100)}%`;
      }
    }
  };
  sync();
  for (const slider of document.querySelectorAll<HTMLInputElement>("[data-volume]")) {
    slider.addEventListener("input", () => {
      const key = slider.dataset.volume as VolumeKey;
      if (!VOLUME_KEYS.includes(key)) return;
      volumes[key] = clampVolume(Number(slider.value));
      saveVolumes(volumes);
      sync();
      onChange?.({ ...volumes });
    });
  }
  return volumes;
}
