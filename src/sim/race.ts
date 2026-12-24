import { TRACK_LENGTH, stationDelta } from "./track.js";

export interface LapState {
  running: boolean;
  lap: number;
  sector: number;
  lapTime: number;
  sectorTime: number;
  sectorTimes: number[];
  bestLap: number | null;
  bestSectors: Array<number | null>;
  lastLap: number | null;
  progress: number;
  wrongWay: boolean;
  finishedLap: boolean;
}

export function createLapState(bestLap: number | null = null): LapState {
  return {
    running: false,
    lap: 1,
    sector: 1,
    lapTime: 0,
    sectorTime: 0,
    sectorTimes: [],
    bestLap,
    bestSectors: [null, null, null],
    lastLap: null,
    progress: 0,
    wrongWay: false,
    finishedLap: false
  };
}

export class LapTracker {
  state: LapState;
  private previousStation = 0;
  private highestProgress = 0;
  private started = false;

  constructor(bestLap: number | null = null) {
    this.state = createLapState(bestLap);
  }

  reset(bestLap = this.state.bestLap): void {
    this.state = createLapState(bestLap);
    this.previousStation = 0;
    this.highestProgress = 0;
    this.started = false;
  }

  update(dt: number, station: number, speed: number, throttle: number): LapState {
    const state = this.state;
    state.finishedLap = false;
    if (!this.started) {
      this.previousStation = station;
      if (throttle > 0.05 || speed > 1) {
        this.started = true;
        state.running = true;
      }
      return state;
    }

    const delta = stationDelta(this.previousStation, station);
    this.previousStation = station;
    state.wrongWay = delta < -0.02 && speed > 3;
    if (state.running) {
      state.lapTime += dt;
      state.sectorTime += dt;
    }

    const progress = station / TRACK_LENGTH;
    state.progress = progress;
    this.highestProgress = Math.max(this.highestProgress, progress);

    const sector = progress < 1 / 3 ? 1 : progress < 2 / 3 ? 2 : 3;
    if (sector > state.sector && delta > 0) {
      const completed = state.sector - 1;
      state.sectorTimes[completed] = state.sectorTime;
      if (state.bestSectors[completed] === null || state.sectorTime < (state.bestSectors[completed] as number)) {
        state.bestSectors[completed] = state.sectorTime;
      }
      state.sector = sector;
      state.sectorTime = 0;
    }

    const crossedStart = delta > 0 && progress < 0.08 && this.highestProgress > 0.86;
    if (crossedStart && state.lapTime > 20) {
      state.sectorTimes[2] = state.sectorTime;
      if (state.bestSectors[2] === null || state.sectorTime < (state.bestSectors[2] as number)) {
        state.bestSectors[2] = state.sectorTime;
      }
      state.lastLap = state.lapTime;
      state.finishedLap = true;
      if (state.bestLap === null || state.lapTime < state.bestLap) state.bestLap = state.lapTime;
      state.lap++;
      state.sector = 1;
      state.lapTime = 0;
      state.sectorTime = 0;
      state.sectorTimes = [];
      this.highestProgress = progress;
    }
    return state;
  }
}

export interface DriftState {
  score: number;
  combo: number;
  active: boolean;
  currentDistance: number;
  linkTimer: number;
  lastDirection: number;
  bestCombo: number;
}

export function createDriftState(): DriftState {
  return { score: 0, combo: 1, active: false, currentDistance: 0, linkTimer: 0, lastDirection: 0, bestCombo: 1 };
}

export class DriftTracker {
  state = createDriftState();
  private covered = new Set<number>();

  reset(): void {
    this.state = createDriftState();
    this.covered.clear();
  }

  update(dt: number, speed: number, slipAngle: number, station: number, contact: boolean): DriftState {
    const state = this.state;
    const slipDegrees = Math.abs(slipAngle) * 180 / Math.PI;
    const drifting = speed > 6 && slipDegrees >= 9 && !contact;
    if (contact) {
      state.combo = 1;
      state.currentDistance = 0;
      state.linkTimer = 0;
      state.active = false;
      return state;
    }

    if (drifting) {
      const direction = Math.sign(slipAngle);
      if (!state.active && state.linkTimer > 0 && state.currentDistance >= 8 && direction !== 0 && direction !== state.lastDirection) {
        state.combo = Math.min(3, state.combo + 0.5);
        state.bestCombo = Math.max(state.bestCombo, state.combo);
        state.currentDistance = 0;
      }
      if (!state.active) state.currentDistance = 0;
      state.active = true;
      state.lastDirection = direction;
      state.linkTimer = 2;
      const distance = speed * dt;
      state.currentDistance += distance;

      // One score bucket per metre of circuit per lap prevents farming by
      // sliding back and forth over the same corner.
      const bucket = Math.floor(station);
      if (!this.covered.has(bucket)) {
        this.covered.add(bucket);
        const angleFactor = 1 + Math.min(1, Math.max(0, (slipDegrees - 9) / 36));
        const speedFactor = 1 + Math.min(1, Math.max(0, (speed - 6) / 24));
        state.score += 5 * angleFactor * speedFactor * state.combo;
      }
    } else {
      if (state.active) state.linkTimer = 2;
      state.active = false;
      state.linkTimer = Math.max(0, state.linkTimer - dt);
      if (state.linkTimer <= 0) {
        state.combo = 1;
        state.currentDistance = 0;
      }
    }
    return state;
  }

  newLap(): void {
    this.covered.clear();
  }
}

export interface GhostSample {
  t: number;
  x: number;
  y: number;
  z: number;
  yaw: number;
  steer: number;
}

export class GhostRecorder {
  samples: GhostSample[] = [];
  private accumulator = 0;

  reset(): void {
    this.samples = [];
    this.accumulator = 0;
  }

  record(dt: number, sample: GhostSample): void {
    this.accumulator += dt;
    if (this.samples.length === 0 || this.accumulator >= 0.1) {
      this.accumulator = 0;
      this.samples.push({
        t: Number(sample.t.toFixed(3)),
        x: Number(sample.x.toFixed(2)),
        y: Number(sample.y.toFixed(2)),
        z: Number(sample.z.toFixed(2)),
        yaw: Number(sample.yaw.toFixed(4)),
        steer: Number(sample.steer.toFixed(3))
      });
    }
  }
}

export function sampleGhost(samples: GhostSample[], time: number): GhostSample | null {
  if (samples.length === 0 || time < samples[0].t || time > samples[samples.length - 1].t) return null;
  let low = 0;
  let high = samples.length - 1;
  while (low < high) {
    const mid = Math.floor((low + high) / 2);
    if (samples[mid].t < time) low = mid + 1;
    else high = mid;
  }
  const b = samples[low];
  const a = samples[Math.max(0, low - 1)];
  const span = Math.max(0.0001, b.t - a.t);
  const t = Math.max(0, Math.min(1, (time - a.t) / span));
  let yawDelta = b.yaw - a.yaw;
  while (yawDelta > Math.PI) yawDelta -= Math.PI * 2;
  while (yawDelta < -Math.PI) yawDelta += Math.PI * 2;
  return {
    t: time,
    x: a.x + (b.x - a.x) * t,
    y: a.y + (b.y - a.y) * t,
    z: a.z + (b.z - a.z) * t,
    yaw: a.yaw + yawDelta * t,
    steer: a.steer + (b.steer - a.steer) * t
  };
}

export function formatTime(seconds: number | null): string {
  if (seconds === null || !Number.isFinite(seconds)) return "--:--.---";
  const minutes = Math.floor(seconds / 60);
  const rest = seconds - minutes * 60;
  return `${minutes}:${rest.toFixed(3).padStart(6, "0")}`;
}
