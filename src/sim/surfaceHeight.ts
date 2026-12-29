// Single source of truth for road elevation.
//
// Physics, the visual road ribbon, road relief, skid decals and the
// contact shadow must all read height from these functions so the
// surfaces agree exactly. Crown and wheel ruts live here, inside the
// one formula, instead of being re-added by individual renderers.
//
// This module is pure and deterministic and imports nothing. The
// sample type is structural (only y and bank are read) so track.ts
// can import this module without a circular dependency: a TrackSample
// satisfies RoadHeightSample as-is.

/** Half width of the paved road in metres. Mirrors ROAD_HALF_WIDTH in track.ts. */
export const ROAD_HALF_WIDTH = 5.55;

/** Constant lift of the road surface above the spline centreline height. */
export const ROAD_BASE_LIFT = 0.04;

/** Peak crown height at the road centre. Falls smoothly to zero at both edges. */
export const ROAD_CROWN_HEIGHT = 0.025;

/** Peak wheel rut depth. Kept small so suspension travel stays calm. */
export const ROAD_RUT_DEPTH = 0.008;

/** Lateral centres of the two wheel tracks on each side of the road. */
export const ROAD_RUT_CENTERS: readonly number[] = [1.95, 3.6];

/** Gaussian width of each rut in metres. */
export const ROAD_RUT_WIDTH = 0.38;

/** Height lost per metre travelled beyond the paved edge. */
export const ROAD_SHOULDER_DROP_RATE = 0.035;

/**
 * Minimal structural view of a track sample. TrackSample from track.ts
 * satisfies this interface without this module importing track.ts.
 */
export interface RoadHeightSample {
  /** Spline centreline height in metres. */
  y: number;
  /** Banking slope: height change per metre of lateral offset, sign included. */
  bank: number;
}

/**
 * Crown profile: a shallow parabola peaking at ROAD_CROWN_HEIGHT on the
 * centreline and reaching exactly zero at both paved edges. Zero beyond
 * the edges, so the shoulder drop takes over with no step.
 */
export function roadCrownDelta(lateral: number, halfWidth: number = ROAD_HALF_WIDTH): number {
  if (!(halfWidth > 0)) return 0;
  const t = lateral / halfWidth;
  const profile = 1 - t * t;
  return profile > 0 ? ROAD_CROWN_HEIGHT * profile : 0;
}

/**
 * Wheel rut profile: two shallow Gaussian dips per side at the wheel
 * track centres. Always zero or negative, never deeper than
 * ROAD_RUT_DEPTH, and effectively zero at the centreline and edges.
 */
export function roadRutDelta(lateral: number): number {
  const abs = Math.abs(lateral);
  let depth = 0;
  for (let i = 0; i < ROAD_RUT_CENTERS.length; i++) {
    const d = (abs - ROAD_RUT_CENTERS[i]) / ROAD_RUT_WIDTH;
    depth += Math.exp(-d * d);
  }
  // The two Gaussians overlap slightly; clamp so the advertised peak
  // depth is a hard bound.
  return -ROAD_RUT_DEPTH * Math.min(1, depth);
}

/** Height lost beyond the paved edge. Zero on the road itself. */
export function roadShoulderDrop(lateral: number, halfWidth: number = ROAD_HALF_WIDTH): number {
  const beyond = Math.abs(lateral) - halfWidth;
  return beyond > 0 ? beyond * ROAD_SHOULDER_DROP_RATE : 0;
}

/**
 * Full lateral profile relative to the banked centreline plane:
 * crown plus ruts minus shoulder drop. Renderers that build their own
 * geometry from a centreline height should add exactly this value.
 */
export function roadProfileDelta(lateral: number, halfWidth: number = ROAD_HALF_WIDTH): number {
  return roadCrownDelta(lateral, halfWidth)
    + roadRutDelta(lateral)
    - roadShoulderDrop(lateral, halfWidth);
}

/**
 * Road surface height at one track sample and lateral offset.
 *
 * Formula: y - bank * lateral + ROAD_BASE_LIFT + roadProfileDelta(lateral)
 *
 * The base lift and bank term match the historical physics height, so
 * wiring this in only adds the synced crown and ruts (at most
 * +0.025 m at the centre, -0.008 m in a rut) and removes the extra
 * shoulder fall the visual ribbon used to add on its own.
 */
export function sampleRoadHeight(sample: RoadHeightSample, lateral: number): number {
  return sample.y - sample.bank * lateral + ROAD_BASE_LIFT + roadProfileDelta(lateral);
}

/**
 * Road surface height between two neighbouring samples. Blend is
 * clamped to 0..1; centreline height and bank are interpolated first,
 * then the same lateral profile is applied, matching how queryTrack
 * interpolates between spline samples.
 */
export function sampleRoadHeightInterpolated(
  sampleA: RoadHeightSample,
  sampleB: RoadHeightSample,
  blend: number,
  lateral: number
): number {
  const t = blend < 0 ? 0 : blend > 1 ? 1 : blend;
  const y = sampleA.y + (sampleB.y - sampleA.y) * t;
  const bank = sampleA.bank + (sampleB.bank - sampleA.bank) * t;
  return y - bank * lateral + ROAD_BASE_LIFT + roadProfileDelta(lateral);
}

/**
 * Alias matching the audit naming. Returns the same height as
 * sampleRoadHeight; it exists so call sites can use the audit term
 * without a second formula ever appearing.
 */
export function sampleRoadSurface(sample: RoadHeightSample, lateral: number): number {
  return sampleRoadHeight(sample, lateral);
}

/**
 * Highest terrain height allowed near the road at this offset, so
 * terrain triangles can never poke through the asphalt. Terrain
 * builders clamp their vertices to at most this value inside the
 * road corridor plus its margin.
 */
export function roadTerrainCeiling(
  sample: RoadHeightSample,
  lateral: number,
  clearance: number = 0.14
): number {
  return sampleRoadHeight(sample, lateral) - clearance;
}
