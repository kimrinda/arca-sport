export type SurfaceKind = "asphalt" | "concrete" | "gravel" | "dirt" | "grass";

export interface TrackSample {
  s: number;
  x: number;
  y: number;
  z: number;
  tx: number;
  tz: number;
  nx: number;
  nz: number;
  heading: number;
  curvature: number;
  bank: number;
  slope: number;
  corridorHalf: number;
  surface: SurfaceKind;
}

export interface TrackQuery {
  sample: TrackSample;
  index: number;
  station: number;
  lateral: number;
  height: number;
  surface: SurfaceKind;
  distance: number;
}

interface ControlPoint { x: number; y: number; z: number }

// Original closed circuit: harbor, estuary bridge, basalt switchbacks,
// coffee and pine highland, lighthouse hairpin, then the rocky coast.
const CONTROL: ControlPoint[] = [
  { x: -220, y: 3, z: 200 },
  { x: -41, y: 2, z: 218 },
  { x: 148, y: 3, z: 204 },
  { x: 311, y: 7, z: 125 },
  { x: 413, y: 15, z: -14 },
  { x: 385, y: 29, z: -179 },
  { x: 246, y: 49, z: -292 },
  { x: 84, y: 69, z: -264 },
  { x: -39, y: 89, z: -350 },
  { x: -204, y: 99, z: -316 },
  { x: -334, y: 87, z: -176 },
  { x: -353, y: 63, z: -14 },
  { x: -411, y: 39, z: 130 },
  { x: -392, y: 24, z: 252 },
  { x: -302, y: 8, z: 234 }
];

const SAMPLE_COUNT = 1800;

function catmull(p0: number, p1: number, p2: number, p3: number, t: number): number {
  const t2 = t * t;
  const t3 = t2 * t;
  return 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3);
}

function wrapIndex(index: number, count: number): number {
  return ((index % count) + count) % count;
}

function angleDelta(a: number, b: number): number {
  let d = a - b;
  while (d > Math.PI) d -= Math.PI * 2;
  while (d < -Math.PI) d += Math.PI * 2;
  return d;
}

export function surfaceAtFraction(fraction: number, lateral: number): SurfaceKind {
  const a = Math.abs(lateral);
  if (a > 7.0) return "grass";
  if (a > 5.55) return "gravel";
  if (fraction > 0.16 && fraction < 0.255) return "concrete";
  if (fraction > 0.47 && fraction < 0.575) return "gravel";
  if (fraction > 0.705 && fraction < 0.775) return "dirt";
  return "asphalt";
}

function corridorAtFraction(fraction: number): number {
  if (fraction > 0.16 && fraction < 0.255) return 6.45;
  if (fraction > 0.545 && fraction < 0.64) return 7.15;
  return 8.8;
}

function buildSamples(): { samples: TrackSample[]; length: number } {
  const dense: ControlPoint[] = [];
  const perSegment = 120;
  for (let i = 0; i < CONTROL.length; i++) {
    const p0 = CONTROL[wrapIndex(i - 1, CONTROL.length)];
    const p1 = CONTROL[i];
    const p2 = CONTROL[wrapIndex(i + 1, CONTROL.length)];
    const p3 = CONTROL[wrapIndex(i + 2, CONTROL.length)];
    for (let j = 0; j < perSegment; j++) {
      const t = j / perSegment;
      dense.push({
        x: catmull(p0.x, p1.x, p2.x, p3.x, t),
        y: catmull(p0.y, p1.y, p2.y, p3.y, t),
        z: catmull(p0.z, p1.z, p2.z, p3.z, t)
      });
    }
  }

  const cumulative = [0];
  for (let i = 1; i <= dense.length; i++) {
    const a = dense[i - 1];
    const b = dense[i % dense.length];
    cumulative.push(cumulative[i - 1] + Math.hypot(b.x - a.x, b.y - a.y, b.z - a.z));
  }
  const length = cumulative[cumulative.length - 1];
  const points: ControlPoint[] = [];
  let cursor = 0;
  for (let i = 0; i < SAMPLE_COUNT; i++) {
    const target = (i / SAMPLE_COUNT) * length;
    while (cursor < cumulative.length - 2 && cumulative[cursor + 1] < target) cursor++;
    const span = Math.max(0.0001, cumulative[cursor + 1] - cumulative[cursor]);
    const t = (target - cumulative[cursor]) / span;
    const a = dense[cursor % dense.length];
    const b = dense[(cursor + 1) % dense.length];
    points.push({
      x: a.x + (b.x - a.x) * t,
      y: a.y + (b.y - a.y) * t,
      z: a.z + (b.z - a.z) * t
    });
  }

  const spacing = length / SAMPLE_COUNT;
  const headings = points.map((_, i) => {
    const a = points[wrapIndex(i - 2, SAMPLE_COUNT)];
    const b = points[wrapIndex(i + 2, SAMPLE_COUNT)];
    return Math.atan2(b.z - a.z, b.x - a.x);
  });

  const samples = points.map((point, i) => {
    const prev = points[wrapIndex(i - 2, SAMPLE_COUNT)];
    const next = points[wrapIndex(i + 2, SAMPLE_COUNT)];
    let tx = next.x - prev.x;
    let tz = next.z - prev.z;
    const mag = Math.max(0.0001, Math.hypot(tx, tz));
    tx /= mag;
    tz /= mag;
    const heading = headings[i];
    const curvature = angleDelta(headings[wrapIndex(i + 3, SAMPLE_COUNT)], headings[wrapIndex(i - 3, SAMPLE_COUNT)]) / (spacing * 6);
    const bank = Math.max(-0.085, Math.min(0.085, curvature * 16));
    const fraction = i / SAMPLE_COUNT;
    return {
      s: i * spacing,
      x: point.x,
      y: point.y,
      z: point.z,
      tx,
      tz,
      nx: -tz,
      nz: tx,
      heading,
      curvature,
      bank,
      slope: (next.y - prev.y) / Math.max(1, Math.hypot(next.x - prev.x, next.z - prev.z)),
      corridorHalf: corridorAtFraction(fraction),
      surface: surfaceAtFraction(fraction, 0)
    };
  });
  return { samples, length };
}

const built = buildSamples();
export const TRACK_SAMPLES = built.samples;
export const TRACK_LENGTH = built.length;
export const TRACK_NAME = "Karang Selatan";
export const ROAD_HALF_WIDTH = 5.55;

export function sampleAtDistance(distance: number): TrackSample {
  const wrapped = ((distance % TRACK_LENGTH) + TRACK_LENGTH) % TRACK_LENGTH;
  const index = Math.floor((wrapped / TRACK_LENGTH) * TRACK_SAMPLES.length) % TRACK_SAMPLES.length;
  return TRACK_SAMPLES[index];
}

export function sampleIndexAtDistance(distance: number): number {
  const wrapped = ((distance % TRACK_LENGTH) + TRACK_LENGTH) % TRACK_LENGTH;
  return Math.floor((wrapped / TRACK_LENGTH) * TRACK_SAMPLES.length) % TRACK_SAMPLES.length;
}

export function heightOnTrack(sample: TrackSample, lateral: number): number {
  const shoulderDrop = Math.max(0, Math.abs(lateral) - ROAD_HALF_WIDTH) * 0.035;
  return sample.y - sample.bank * lateral + 0.04 - shoulderDrop;
}

export function queryTrack(x: number, z: number, hintIndex = 0): TrackQuery {
  const count = TRACK_SAMPLES.length;
  let bestIndex = wrapIndex(hintIndex, count);
  let bestDistanceSq = Number.POSITIVE_INFINITY;

  const consider = (index: number) => {
    const sample = TRACK_SAMPLES[index];
    const dx = x - sample.x;
    const dz = z - sample.z;
    const d2 = dx * dx + dz * dz;
    if (d2 < bestDistanceSq) {
      bestDistanceSq = d2;
      bestIndex = index;
    }
  };

  if (hintIndex >= 0) {
    for (let offset = -110; offset <= 110; offset++) consider(wrapIndex(hintIndex + offset, count));
    // A teleport or a large slide can leave the local window. Fall back to a
    // coarse global pass only when the local answer is implausibly far away.
    if (bestDistanceSq > 55 * 55) {
      for (let i = 0; i < count; i += 6) consider(i);
      const coarse = bestIndex;
      for (let offset = -8; offset <= 8; offset++) consider(wrapIndex(coarse + offset, count));
    }
  } else {
    for (let i = 0; i < count; i += 4) consider(i);
    const coarse = bestIndex;
    for (let offset = -6; offset <= 6; offset++) consider(wrapIndex(coarse + offset, count));
  }

  const sample = TRACK_SAMPLES[bestIndex];
  const dx = x - sample.x;
  const dz = z - sample.z;
  const along = dx * sample.tx + dz * sample.tz;
  const lateral = dx * sample.nx + dz * sample.nz;
  const station = ((sample.s + along) % TRACK_LENGTH + TRACK_LENGTH) % TRACK_LENGTH;
  const fraction = station / TRACK_LENGTH;
  return {
    sample,
    index: bestIndex,
    station,
    lateral,
    height: heightOnTrack(sample, lateral),
    surface: surfaceAtFraction(fraction, lateral),
    distance: Math.sqrt(bestDistanceSq)
  };
}

export function stationDelta(from: number, to: number): number {
  let delta = to - from;
  if (delta > TRACK_LENGTH / 2) delta -= TRACK_LENGTH;
  if (delta < -TRACK_LENGTH / 2) delta += TRACK_LENGTH;
  return delta;
}

export function startPose(): { x: number; y: number; z: number; yaw: number; station: number; index: number } {
  const sample = TRACK_SAMPLES[0];
  return {
    x: sample.x,
    y: heightOnTrack(sample, 0),
    z: sample.z,
    yaw: sample.heading,
    station: 0,
    index: 0
  };
}
