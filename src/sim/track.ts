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

// Original closed circuit: harbor, estuary bridge, then a steep
// mountain pass through basalt switchbacks, coffee and pine highland,
// and the lighthouse hairpin, then a steep rocky coast descent. The
// pass crest sits near 118 m so climb and descent grades, slope force,
// braking zones, cliff, and ravine all read as one mountain road.
const CONTROL: ControlPoint[] = [
  { x: -220, y: 3, z: 200 },
  { x: -41, y: 2, z: 218 },
  { x: 148, y: 3, z: 204 },
  { x: 311, y: 6, z: 125 },
  { x: 413, y: 13, z: -14 },
  { x: 385, y: 27, z: -179 },
  { x: 246, y: 52, z: -292 },
  { x: 84, y: 78, z: -264 },
  { x: -39, y: 104, z: -350 },
  { x: -204, y: 118, z: -316 },
  { x: -334, y: 98, z: -176 },
  { x: -353, y: 68, z: -14 },
  { x: -411, y: 40, z: 130 },
  { x: -392, y: 23, z: 252 },
  { x: -302, y: 7, z: 234 }
];

// Mountain pass sector in lap fraction. The climb runs through the
// switchbacks and coffee highland, the crest and lighthouse hairpin
// sit near fraction 0.60 to 0.70, and the descent drops down the
// rocky coast. Render terrain, guardrail, and tests share this range
// so cliff side, ravine side, and corridor width cannot drift apart.
export const MOUNTAIN_PASS = {
  startFraction: 0.335,
  crestFraction: 0.66,
  endFraction: 0.875,
  // The cliff and ravine swap sides across the crest saddle. Before
  // the swap the coffee terrace wall is on positive lateral and the
  // ravine on negative lateral. After it the inland cliff is on
  // negative lateral and the coast ravine on positive lateral.
  sideSwapStart: 0.478,
  sideSwapEnd: 0.518
} as const;

export function mountainPassWeight(fraction: number): number {
  const f = ((fraction % 1) + 1) % 1;
  const rise = Math.min(1, Math.max(0,
    (f - MOUNTAIN_PASS.startFraction) / 0.035));
  const fall = Math.min(1, Math.max(0,
    (MOUNTAIN_PASS.endFraction - f) / 0.035));
  const t = Math.min(rise, fall);
  return t * t * (3 - 2 * t);
}

/** Positive when the cliff is on positive lateral, negative after swap. */
export function mountainPassCliffSide(fraction: number): number {
  const f = ((fraction % 1) + 1) % 1;
  const t = Math.min(1, Math.max(0,
    (f - MOUNTAIN_PASS.sideSwapStart) /
    (MOUNTAIN_PASS.sideSwapEnd - MOUNTAIN_PASS.sideSwapStart)));
  const smooth = t * t * (3 - 2 * t);
  return 1 - smooth * 2;
}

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
  // The mountain pass shoulder is narrow: cliff toe and ravine lip sit
  // close enough to read at chase distance, while corridor collision
  // still scrapes and deflects instead of dropping the car.
  const pass = mountainPassWeight(fraction);
  if (pass > 0) {
    const hairpin = fraction > 0.545 && fraction < 0.64 ? 7.35 : 7.65;
    return 8.8 + (hairpin - 8.8) * pass;
  }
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
  // Interpolate height and bank between spline samples. Samples sit
  // 1.34 m apart, so returning the nearest sample height made the
  // road a staircase: on an 18 percent grade each boundary jumped
  // the contact patches about 0.25 m in one step, which read as the
  // tyres sinking, freeing, sinking again with extreme judder on
  // visually flat asphalt. The fitted road plane can only be as
  // smooth as the heights fed into it.
  const spacing = TRACK_LENGTH / count;
  const neighbour = TRACK_SAMPLES[wrapIndex(
    bestIndex + (along >= 0 ? 1 : -1), count)];
  const blend = Math.min(1, Math.abs(along) / spacing);
  const interpY = sample.y + (neighbour.y - sample.y) * blend;
  const interpBank = sample.bank + (neighbour.bank - sample.bank) * blend;
  const shoulderDrop = Math.max(0, Math.abs(lateral) - ROAD_HALF_WIDTH) * 0.035;
  return {
    sample,
    index: bestIndex,
    station,
    lateral,
    height: interpY - interpBank * lateral + 0.04 - shoulderDrop,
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
