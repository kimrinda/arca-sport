import * as THREE from "three";
import {
  startupScheduler,
  yieldToNextFrame,
  type StartupScheduler
} from "./startupScheduler.js";

// Chunked merge, work scheduling and shadow proxy decimation for
// authored asset startup and frame cost.
//
// Authored instantiation cost is not download alone: each template
// pays a synchronous merge in authoredAssets.ts, then every cell
// pays material clones and InstancedMesh construction inside one
// apply queue slice. The yield in world.ts only checks the clock
// between cells, so one large template merge or one dense cell
// can hold the main thread far past a frame.
//
// - YieldScheduler owns a millisecond budget and yields to the
//   next frame through the shared startup scheduler.
// - mergePartsProgressive preallocates typed arrays once and
//   copies prim attributes in slices, yielding when the budget
//   expires, instead of growing JS number arrays vertex by vertex.
// - runChunked applies the same budget to cell instantiation
//   loops so wave jobs interleave with rendering and GLB parse.
// - decimateShadowProxyGeometry welds a position only shadow
//   proxy onto a coarse grid. authoredAssets.ts uses it for every
//   building super cell and multi prim template proxy, because
//   the full opaque triangle set replayed into the shadow map
//   was roughly a tenth of the whole coffee frame on its own.
//
// Feel batch 3: authoredAssets.ts now drives its merge through
// generator steps under the shared startup scheduler, so the
// synchronous mergePrims and the async variant share one code
// path. YieldScheduler below is kept for mergePartsProgressive
// and runChunked callers, but its yield is the scheduler frame
// yield and its slices land in the shared long task stats.
// Remaining integration is coordinator owned: world.ts cell
// instantiation switching to the async authored variants.

export interface YieldStats {
  slices: number;
  yields: number;
  maxSliceMs: number;
  totalMs: number;
}

export class YieldScheduler {
  private sliceStart = performance.now();
  private finished = false;
  readonly stats: YieldStats = {
    slices: 0, yields: 0, maxSliceMs: 0, totalMs: 0
  };

  constructor(
    private readonly budgetMs = 8,
    private readonly label = "progressive-merge",
    private readonly scheduler: StartupScheduler = startupScheduler
  ) {}

  /** Call inside hot loops. Yields only when the budget expired.
   *  The yield is a frame yield through the shared startup
   *  scheduler, not a bare MessageChannel hop: a message hop
   *  can run slice after slice inside one frame and still
   *  starve paint, which is the frozen loading card this work
   *  exists to remove. Hidden tabs fall back to MessageChannel
   *  inside yieldToNextFrame so waves never stall there. */
  async checkpoint(): Promise<void> {
    const slice = performance.now() - this.sliceStart;
    if (slice < this.budgetMs) return;
    this.stats.slices += 1;
    this.stats.maxSliceMs = Math.max(this.stats.maxSliceMs, slice);
    this.stats.totalMs += slice;
    this.stats.yields += 1;
    this.scheduler.recordSlice(this.label, slice, true);
    await yieldToNextFrame();
    this.sliceStart = performance.now();
  }

  /** Close the final slice into the stats. */
  finish(): YieldStats {
    if (this.finished) return this.stats;
    this.finished = true;
    const slice = performance.now() - this.sliceStart;
    this.stats.slices += 1;
    this.stats.maxSliceMs = Math.max(this.stats.maxSliceMs, slice);
    this.stats.totalMs += slice;
    if (slice > 0.05) this.scheduler.recordSlice(this.label, slice, false);
    return this.stats;
  }
}

/** One prim worth of attributes, already transformed to template
 *  space by the caller. Color is per vertex RGB. */
export interface MergePart {
  position: Float32Array;
  normal: Float32Array;
  uv: Float32Array;
  color: Float32Array;
  index: Uint32Array;
}

export interface MergedArrays {
  position: Float32Array;
  normal: Float32Array;
  uv: Float32Array;
  color: Float32Array;
  index: Uint32Array;
  vertexCount: number;
  triangleCount: number;
}

const COPY_CHUNK_VERTICES = 8192;

/**
 * Merge prim attribute arrays into preallocated typed arrays,
 * yielding to the scheduler between copy chunks. The copy itself
 * is typed array set, which is memcpy speed; the old merge paid
 * four JS array pushes per vertex plus a Float32Array conversion
 * of the grown arrays at the end.
 */
export async function mergePartsProgressive(
  parts: readonly MergePart[],
  scheduler: YieldScheduler
): Promise<MergedArrays> {
  let vertexCount = 0;
  let indexCount = 0;
  for (const part of parts) {
    vertexCount += part.position.length / 3;
    indexCount += part.index.length;
  }
  const merged: MergedArrays = {
    position: new Float32Array(vertexCount * 3),
    normal: new Float32Array(vertexCount * 3),
    uv: new Float32Array(vertexCount * 2),
    color: new Float32Array(vertexCount * 3),
    index: new Uint32Array(indexCount),
    vertexCount,
    triangleCount: indexCount / 3
  };
  let vertexBase = 0;
  let indexBase = 0;
  for (const part of parts) {
    const partVertices = part.position.length / 3;
    for (let start = 0; start < partVertices; start += COPY_CHUNK_VERTICES) {
      const end = Math.min(partVertices, start + COPY_CHUNK_VERTICES);
      merged.position.set(
        part.position.subarray(start * 3, end * 3), (vertexBase + start) * 3);
      merged.normal.set(
        part.normal.subarray(start * 3, end * 3), (vertexBase + start) * 3);
      merged.uv.set(
        part.uv.subarray(start * 2, end * 2), (vertexBase + start) * 2);
      merged.color.set(
        part.color.subarray(start * 3, end * 3), (vertexBase + start) * 3);
      await scheduler.checkpoint();
    }
    for (let i = 0; i < part.index.length; i++) {
      merged.index[indexBase + i] = vertexBase + part.index[i];
      if ((i & 16383) === 16383) await scheduler.checkpoint();
    }
    vertexBase += partVertices;
    indexBase += part.index.length;
    await scheduler.checkpoint();
  }
  return merged;
}

/** Build a BufferGeometry from merged arrays. Bounding sphere is
 *  computed by the caller when the template needs it, since it is
 *  a full vertex scan that belongs in its own budget slice. */
export function geometryFromMerged(merged: MergedArrays): THREE.BufferGeometry {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute(
    "position", new THREE.BufferAttribute(merged.position, 3));
  geometry.setAttribute(
    "normal", new THREE.BufferAttribute(merged.normal, 3));
  geometry.setAttribute("uv", new THREE.BufferAttribute(merged.uv, 2));
  geometry.setAttribute(
    "color", new THREE.BufferAttribute(merged.color, 3));
  geometry.setIndex(new THREE.BufferAttribute(merged.index, 1));
  return geometry;
}

/**
 * Run a per item job (cell instantiation, material clone batch)
 * under a shared yield budget. Items run in order; the scheduler
 * yields between items whenever the slice budget expired, so a
 * wave of hundreds of cells never becomes one long task.
 */
export async function runChunked<T>(
  items: readonly T[],
  job: (item: T, index: number) => void | Promise<void>,
  scheduler: YieldScheduler
): Promise<YieldStats> {
  for (let i = 0; i < items.length; i++) {
    await job(items[i], i);
    await scheduler.checkpoint();
  }
  return scheduler.finish();
}

export interface ShadowProxyStats {
  trianglesBefore: number;
  trianglesAfter: number;
  verticesBefore: number;
  verticesAfter: number;
  cellSize: number;
}

/**
 * Weld a position only shadow proxy onto a coarse grid and drop
 * the degenerate and duplicate triangles that fall out.
 *
 * Why: a building super cell proxy used to replay every opaque
 * triangle into the shadow map, roof tiles, timber beams, sacks
 * and all. At High the shadow camera spans about 204 m over a
 * 2048 map, so one texel is about 10 cm and detail under a
 * 20 cm grid cannot resolve in the shadow it casts. Clustering
 * moves a silhouette edge by at most half a cell diagonal,
 * about one to two texels, while collapsing the dense authored
 * detail that made the proxy cost as much as the building.
 *
 * Welded vertices take the centroid of their cell, so a wall
 * base does not sink or float by a full cell. Triangles that
 * survive keep their winding. The input geometry is not
 * modified; the caller owns disposal of both.
 */
export type DecimatedProxy = {
  geometry: THREE.BufferGeometry;
  stats: ShadowProxyStats;
};

/**
 * Generator form of the decimation below. It yields every
 * 32768 vertices or indices so the async driver can check the
 * frame budget inside what used to be one synchronous pass
 * over a whole building super cell proxy. The synchronous
 * export drains the same generator, so both paths produce
 * identical geometry.
 */
export function* decimateShadowProxySteps(
  source: THREE.BufferGeometry,
  cellSize = 0.2
): Generator<void, DecimatedProxy, void> {
  const position = source.attributes.position as THREE.BufferAttribute;
  const vertexCount = position.count;
  const sourceIndex = source.index;
  const trianglesBefore = Math.floor(
    (sourceIndex ? sourceIndex.count : vertexCount) / 3);
  const fallback = (): { geometry: THREE.BufferGeometry; stats: ShadowProxyStats } => ({
    geometry: source,
    stats: {
      trianglesBefore, trianglesAfter: trianglesBefore,
      verticesBefore: vertexCount, verticesAfter: vertexCount, cellSize
    }
  });
  if (vertexCount === 0 || trianglesBefore === 0 || !(cellSize > 0)) {
    return fallback();
  }
  const pos = position.array as ArrayLike<number>;
  const itemSize = position.itemSize;
  let minX = Number.POSITIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let minZ = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;
  let maxZ = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < vertexCount; i++) {
    const x = pos[i * itemSize];
    const y = pos[i * itemSize + 1];
    const z = pos[i * itemSize + 2];
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (z < minZ) minZ = z;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
    if (z > maxZ) maxZ = z;
    if ((i & 32767) === 32767) yield;
  }
  const inv = 1 / cellSize;
  const gridX = Math.floor((maxX - minX) * inv) + 1;
  const gridY = Math.floor((maxY - minY) * inv) + 1;
  const gridZ = Math.floor((maxZ - minZ) * inv) + 1;
  // Numeric cell keys stay exact in float64 while each axis
  // fits 17 bits, which covers a 26 km proxy at 20 cm cells.
  // Anything larger keeps the full proxy rather than risking a
  // key collision welding distant geometry together.
  if (gridX > 131072 || gridY > 131072 || gridZ > 131072) return fallback();
  const cellOf = new Map<number, number>();
  const remap = new Uint32Array(vertexCount);
  const sums: number[] = [];
  const counts: number[] = [];
  for (let i = 0; i < vertexCount; i++) {
    const x = pos[i * itemSize];
    const y = pos[i * itemSize + 1];
    const z = pos[i * itemSize + 2];
    const qx = Math.floor((x - minX) * inv);
    const qy = Math.floor((y - minY) * inv);
    const qz = Math.floor((z - minZ) * inv);
    const key = (qx * 131072 + qy) * 131072 + qz;
    let welded = cellOf.get(key);
    if (welded === undefined) {
      welded = counts.length;
      cellOf.set(key, welded);
      sums.push(0, 0, 0);
      counts.push(0);
    }
    remap[i] = welded;
    sums[welded * 3] += x;
    sums[welded * 3 + 1] += y;
    sums[welded * 3 + 2] += z;
    counts[welded] += 1;
    if ((i & 32767) === 32767) yield;
  }
  const weldedCount = counts.length;
  const positions = new Float32Array(weldedCount * 3);
  for (let i = 0; i < weldedCount; i++) {
    const n = counts[i];
    positions[i * 3] = sums[i * 3] / n;
    positions[i * 3 + 1] = sums[i * 3 + 1] / n;
    positions[i * 3 + 2] = sums[i * 3 + 2] / n;
  }
  const indexCount = sourceIndex ? sourceIndex.count : vertexCount;
  const sourceIndices = sourceIndex
    ? sourceIndex.array as ArrayLike<number> : null;
  const indices = new Uint32Array(indexCount);
  let written = 0;
  // Duplicate removal with an exact numeric key while welded
  // vertex ids fit 17 bits each. Past that, degenerate removal
  // alone still applies and duplicates are rare enough to keep.
  const seen = weldedCount <= 131072 ? new Set<number>() : null;
  for (let t = 0; t + 2 < indexCount; t += 3) {
    const a = remap[sourceIndices ? sourceIndices[t] : t];
    const b = remap[sourceIndices ? sourceIndices[t + 1] : t + 1];
    const c = remap[sourceIndices ? sourceIndices[t + 2] : t + 2];
    if (a === b || b === c || a === c) continue;
    if (seen) {
      const lo = Math.min(a, b, c);
      const hi = Math.max(a, b, c);
      const mid = a + b + c - lo - hi;
      const key = (lo * 131072 + mid) * 131072 + hi;
      if (seen.has(key)) continue;
      seen.add(key);
    }
    indices[written++] = a;
    indices[written++] = b;
    indices[written++] = c;
    if (t > 0 && t % 49152 === 0) yield;
  }
  if (written === 0) return fallback();
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geometry.setIndex(new THREE.BufferAttribute(indices.slice(0, written), 1));
  geometry.computeBoundingSphere();
  return {
    geometry,
    stats: {
      trianglesBefore,
      trianglesAfter: written / 3,
      verticesBefore: vertexCount,
      verticesAfter: weldedCount,
      cellSize
    }
  };
}

export function decimateShadowProxyGeometry(
  source: THREE.BufferGeometry,
  cellSize = 0.2
): DecimatedProxy {
  const steps = decimateShadowProxySteps(source, cellSize);
  let next = steps.next();
  while (!next.done) next = steps.next();
  return next.value;
}

/** Async decimation under a frame slice budget. The slice
 *  checkpoint only yields to the next frame when the budget
 *  has actually expired, so small proxies stay one slice. */
export async function decimateShadowProxyGeometryAsync(
  source: THREE.BufferGeometry,
  cellSize = 0.2,
  scheduler: StartupScheduler = startupScheduler,
  label = "shadow-proxy-decimate"
): Promise<DecimatedProxy> {
  const slice = scheduler.createSlice(label);
  try {
    const steps = decimateShadowProxySteps(source, cellSize);
    let next = steps.next();
    while (!next.done) {
      await slice.checkpoint();
      next = steps.next();
    }
    return next.value;
  } finally {
    slice.finish();
  }
}
