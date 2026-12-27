import * as THREE from "three";

// Frame budget scheduler for startup work: authored merge and
// instantiation chunks, texture GPU upload, shader precompile.
//
// Why this exists: the authored waves in world.ts yield only
// between cells and only after a 64 ms slice, so one building
// super cell merge, one template merge, or the first frame
// texture upload plus shader compile burst can hold the main
// thread far past a frame while the loading card looks frozen.
// This scheduler owns one priority queue and one millisecond
// budget per frame. Work runs in slices, then yields to the
// next animation frame, so rendering, GLB parse callbacks and
// input interleave with startup instead of queueing behind it.
//
// Priority order, highest first: critical, high, normal, low.
// A low task that has waited past the aging window is promoted
// ahead of newer work so wave 4 refinement cannot starve
// forever behind a stream of normal tasks. Tasks are isolated:
// one rejection never kills the pump.
//
// Long task accounting: every task run and every slice is
// timed. Counts over the 50 ms long task threshold and over
// one 60 Hz frame are kept, per label aggregates are kept, and
// a compact summary is published on document.body.dataset so a
// capture or a playtest screenshot can prove startup behaviour
// without a profiler. When the browser exposes the longtask
// PerformanceObserver entry type, observed long tasks are
// counted too; that number includes work this scheduler did
// not run, which is the point of keeping both.

export type StartupPriority = "critical" | "high" | "normal" | "low";

const PRIORITY_RANK: Record<StartupPriority, number> = {
  critical: 0,
  high: 1,
  normal: 2,
  low: 3
};

export interface StartupSchedulerOptions {
  /** Main thread budget per frame slice, milliseconds. The
   *  default 6 ms leaves room for render submission inside a
   *  16.7 ms frame; loading only phases may raise it to 10. */
  budgetMs?: number;
  /** A queued task older than this is promoted one rank at a
   *  time when the next task is picked. Default 2000 ms. */
  agingMs?: number;
  /** Publish stats to document.body.dataset. Default true. */
  publishDataset?: boolean;
}

export interface StartupLabelStats {
  runs: number;
  totalMs: number;
  maxMs: number;
  longTasks: number;
}

export interface StartupStats {
  queued: number;
  running: boolean;
  tasksRun: number;
  slices: number;
  yields: number;
  busyMs: number;
  maxTaskMs: number;
  maxSliceMs: number;
  /** Task runs over 50 ms, the long task threshold. */
  longTasks: number;
  /** Task runs over one 60 Hz frame, 16.7 ms. */
  overFrameTasks: number;
  /** Long tasks seen by PerformanceObserver, all sources. */
  observedLongTasks: number;
  observedLongTaskMs: number;
  lastLabel: string;
  byLabel: Record<string, StartupLabelStats>;
}

interface QueuedTask {
  label: string;
  priority: StartupPriority;
  enqueuedAt: number;
  sequence: number;
  run: () => unknown;
  resolve: (value: never) => void;
  reject: (error: unknown) => void;
}

const LONG_TASK_MS = 50;
const FRAME_MS = 16.7;

let sharedChannel: MessageChannel | null = null;
const channelWaiters: Array<() => void> = [];

function yieldViaMessageChannel(): Promise<void> {
  if (typeof MessageChannel === "undefined") {
    return new Promise((resolve) => setTimeout(resolve, 0));
  }
  if (!sharedChannel) {
    sharedChannel = new MessageChannel();
    // One handler for the life of the channel, draining a
    // waiter queue. Assigning onmessage per yield drops every
    // concurrent waiter except the last.
    sharedChannel.port1.onmessage = () => {
      const waiters = channelWaiters.splice(0, channelWaiters.length);
      for (const resolve of waiters) resolve();
    };
  }
  return new Promise((resolve) => {
    channelWaiters.push(resolve);
    (sharedChannel as MessageChannel).port2.postMessage(null);
  });
}

/**
 * Yield until the next frame can paint. requestAnimationFrame
 * is the honest frame boundary, but it pauses in a hidden tab
 * and can starve under memory pressure, so it races a 100 ms
 * timer; a hidden document goes straight to MessageChannel,
 * which timer throttling does not clamp. The race loser is
 * harmless: a late animation frame callback resolves an
 * already settled promise.
 */
export function yieldToNextFrame(): Promise<void> {
  const hidden = typeof document !== "undefined" && document.hidden;
  if (hidden || typeof requestAnimationFrame === "undefined") {
    return yieldViaMessageChannel();
  }
  return Promise.race([
    new Promise<void>((resolve) => requestAnimationFrame(() => resolve())),
    new Promise<void>((resolve) => setTimeout(resolve, 100))
  ]);
}

export class StartupScheduler {
  private budgetMs: number;
  private readonly agingMs: number;
  private readonly publishDataset: boolean;
  private queue: QueuedTask[] = [];
  private sequence = 0;
  private pumping = false;
  private paused = false;
  private drainWaiters: Array<() => void> = [];
  private observer: PerformanceObserver | null = null;

  private tasksRun = 0;
  private slices = 0;
  private yields = 0;
  private busyMs = 0;
  private maxTaskMs = 0;
  private maxSliceMs = 0;
  private longTasks = 0;
  private overFrameTasks = 0;
  private observedLongTasks = 0;
  private observedLongTaskMs = 0;
  private lastLabel = "";
  private readonly byLabel = new Map<string, StartupLabelStats>();

  constructor(options: StartupSchedulerOptions = {}) {
    this.budgetMs = clampBudget(options.budgetMs ?? 6);
    this.agingMs = Math.max(0, options.agingMs ?? 2000);
    this.publishDataset = options.publishDataset ?? true;
    this.observeLongTasks();
  }

  /** Raise the budget while only the loading card is up, lower
   *  it once the player is driving. Applies to the next slice. */
  setBudgetMs(budgetMs: number): void {
    this.budgetMs = clampBudget(budgetMs);
  }

  get budget(): number {
    return this.budgetMs;
  }

  get pending(): number {
    return this.queue.length;
  }

  pause(): void {
    this.paused = true;
  }

  resume(): void {
    if (!this.paused) return;
    this.paused = false;
    void this.pump();
  }

  /**
   * Queue one unit of work. The run callback should itself be
   * short, or chunked through createSlice checkpoints; the
   * scheduler bounds how many units run per frame, it cannot
   * preempt a single synchronous callback. The returned
   * promise settles with the task. A task must not await
   * another task on the same scheduler: the pump is serial,
   * so that deadlocks. Chain enqueues outside the task, as
   * enqueueSteps does.
   */
  enqueue<T>(
    label: string,
    priority: StartupPriority,
    run: () => T | Promise<T>
  ): Promise<T> {
    return new Promise<T>((resolve, reject) => {
      this.queue.push({
        label,
        priority,
        enqueuedAt: performance.now(),
        sequence: this.sequence++,
        run,
        resolve: resolve as (value: never) => void,
        reject
      });
      this.publish();
      void this.pump();
    });
  }

  /**
   * Queue a generator of steps as one logical job. Each step
   * is a separate queue entry at the same priority, requeued
   * behind work that arrived meanwhile, so a long merge
   * interleaves with higher priority uploads instead of
   * monopolising the queue through its whole duration. The
   * generator return value resolves the promise.
   */
  enqueueSteps<T>(
    label: string,
    priority: StartupPriority,
    steps: Generator<void, T, void>
  ): Promise<T> {
    // Chain outside the task: returning the next enqueue
    // promise from inside the task would deadlock the serial
    // pump, which cannot pick the next step while it awaits
    // the current one.
    const stepOnce = (): Promise<T> =>
      this.enqueue(label, priority, () => steps.next())
        .then((next) => (next.done ? next.value : stepOnce()));
    return stepOnce();
  }

  /**
   * A slice tracker for chunked loops that are already running
   * inside an async function, such as a merge driven by
   * authoredAssets. Call checkpoint inside the hot loop; it
   * yields to the next frame only when the slice budget has
   * expired, and records the slice in the shared stats either
   * way. This is the piece that bounds one super cell merge.
   */
  createSlice(label: string, budgetMs?: number): FrameSlice {
    return new FrameSlice(this, label, clampBudget(budgetMs ?? this.budgetMs));
  }

  /** Resolves when the queue is empty and no slice is running. */
  drain(): Promise<StartupStats> {
    if (this.queue.length === 0 && !this.pumping) {
      return Promise.resolve(this.stats());
    }
    return new Promise((resolve) => {
      this.drainWaiters.push(() => resolve(this.stats()));
    });
  }

  stats(): StartupStats {
    const byLabel: Record<string, StartupLabelStats> = {};
    for (const [label, entry] of this.byLabel) byLabel[label] = { ...entry };
    return {
      queued: this.queue.length,
      running: this.pumping,
      tasksRun: this.tasksRun,
      slices: this.slices,
      yields: this.yields,
      busyMs: Math.round(this.busyMs),
      maxTaskMs: Math.round(this.maxTaskMs * 10) / 10,
      maxSliceMs: Math.round(this.maxSliceMs * 10) / 10,
      longTasks: this.longTasks,
      overFrameTasks: this.overFrameTasks,
      observedLongTasks: this.observedLongTasks,
      observedLongTaskMs: Math.round(this.observedLongTaskMs),
      lastLabel: this.lastLabel,
      byLabel
    };
  }

  /** Internal: record one finished slice. FrameSlice slices
   *  count toward their label; pump slices pass countLabel
   *  false because each task in the slice already recorded
   *  its own label, and counting both would double every
   *  queued task in the per label aggregates. */
  recordSlice(
    label: string, sliceMs: number, yielded: boolean, countLabel = true
  ): void {
    this.slices += 1;
    if (yielded) this.yields += 1;
    this.busyMs += sliceMs;
    this.maxSliceMs = Math.max(this.maxSliceMs, sliceMs);
    this.lastLabel = label;
    if (countLabel) this.recordLabel(label, sliceMs);
    this.publish();
  }

  private recordLabel(label: string, ms: number): void {
    let entry = this.byLabel.get(label);
    if (!entry) {
      entry = { runs: 0, totalMs: 0, maxMs: 0, longTasks: 0 };
      this.byLabel.set(label, entry);
    }
    entry.runs += 1;
    entry.totalMs += ms;
    entry.maxMs = Math.max(entry.maxMs, ms);
    if (ms > LONG_TASK_MS) entry.longTasks += 1;
  }

  private pickNext(): QueuedTask | undefined {
    if (this.queue.length === 0) return undefined;
    const now = performance.now();
    let bestIndex = 0;
    let bestRank = Number.POSITIVE_INFINITY;
    for (let i = 0; i < this.queue.length; i++) {
      const task = this.queue[i];
      let rank = PRIORITY_RANK[task.priority];
      if (this.agingMs > 0) {
        const waited = now - task.enqueuedAt;
        rank = Math.max(0, rank - Math.floor(waited / this.agingMs));
      }
      // Strictly lower rank wins; equal rank keeps queue order,
      // which is enqueue order, so same priority work is FIFO.
      if (rank < bestRank) {
        bestRank = rank;
        bestIndex = i;
      }
    }
    return this.queue.splice(bestIndex, 1)[0];
  }

  private async pump(): Promise<void> {
    if (this.pumping || this.paused) return;
    this.pumping = true;
    try {
      while (!this.paused && this.queue.length > 0) {
        const sliceStart = performance.now();
        // Run tasks until the frame budget expires. At least
        // one task always runs, so a single task larger than
        // the budget still makes progress and is reported in
        // the long task stats instead of deadlocking the queue.
        for (;;) {
          const task = this.pickNext();
          if (!task) break;
          const taskStart = performance.now();
          let value: unknown;
          let failure: unknown;
          let failed = false;
          try {
            value = await task.run();
          } catch (error) {
            failed = true;
            failure = error;
          }
          const taskMs = performance.now() - taskStart;
          this.tasksRun += 1;
          this.maxTaskMs = Math.max(this.maxTaskMs, taskMs);
          if (taskMs > LONG_TASK_MS) this.longTasks += 1;
          if (taskMs > FRAME_MS) this.overFrameTasks += 1;
          this.lastLabel = task.label;
          this.recordLabel(task.label, taskMs);
          // Settle after recording, so a caller awaiting the
          // enqueue promise reads stats that include its task.
          if (failed) task.reject(failure);
          else task.resolve(value as never);
          if (performance.now() - sliceStart >= this.budgetMs) break;
          if (this.paused || this.queue.length === 0) break;
        }
        const sliceMs = performance.now() - sliceStart;
        const moreWork = !this.paused && this.queue.length > 0;
        this.recordSlice(this.lastLabel || "startup", sliceMs, moreWork, false);
        if (moreWork) await yieldToNextFrame();
      }
    } finally {
      this.pumping = false;
      this.publish();
      if (this.queue.length === 0) {
        const waiters = this.drainWaiters.splice(0, this.drainWaiters.length);
        for (const resolve of waiters) resolve();
      } else if (!this.paused) {
        void this.pump();
      }
    }
  }

  private observeLongTasks(): void {
    if (typeof PerformanceObserver === "undefined") return;
    try {
      this.observer = new PerformanceObserver((list) => {
        for (const entry of list.getEntries()) {
          this.observedLongTasks += 1;
          this.observedLongTaskMs += entry.duration;
        }
        this.publish();
      });
      this.observer.observe({ entryTypes: ["longtask"] });
    } catch {
      // Safari and older engines have no longtask entry type.
      // Scheduler side timing above still applies.
      this.observer = null;
    }
  }

  private publish(): void {
    if (!this.publishDataset || typeof document === "undefined") return;
    const data = document.body.dataset;
    data.arcaStartupQueue = String(this.queue.length);
    data.arcaStartupTasks = String(this.tasksRun);
    data.arcaStartupSlices = String(this.slices);
    data.arcaStartupBusyMs = String(Math.round(this.busyMs));
    data.arcaStartupMaxTaskMs = String(Math.round(this.maxTaskMs));
    data.arcaStartupMaxSliceMs = String(Math.round(this.maxSliceMs));
    data.arcaStartupLongTasks = String(this.longTasks);
    data.arcaStartupOverFrameTasks = String(this.overFrameTasks);
    data.arcaStartupObservedLongTasks = String(this.observedLongTasks);
    data.arcaStartupObservedLongTaskMs =
      String(Math.round(this.observedLongTaskMs));
    data.arcaStartupLabel = this.lastLabel;
    data.arcaStartupBudgetMs = String(this.budgetMs);
  }
}

function clampBudget(budgetMs: number): number {
  if (!Number.isFinite(budgetMs)) return 6;
  return Math.min(50, Math.max(1, budgetMs));
}

/**
 * Budget tracker for one chunked loop. checkpoint is cheap
 * when the budget has not expired, one performance.now read,
 * so hot loops can call it every few thousand vertices.
 */
export class FrameSlice {
  private sliceStart = performance.now();
  private finished = false;

  constructor(
    private readonly scheduler: StartupScheduler,
    private readonly label: string,
    private readonly budgetMs: number
  ) {}

  async checkpoint(): Promise<void> {
    const now = performance.now();
    const sliceMs = now - this.sliceStart;
    if (sliceMs < this.budgetMs) return;
    this.scheduler.recordSlice(this.label, sliceMs, true);
    await yieldToNextFrame();
    this.sliceStart = performance.now();
  }

  /** Close the final partial slice into the stats. */
  finish(): void {
    if (this.finished) return;
    this.finished = true;
    const sliceMs = performance.now() - this.sliceStart;
    if (sliceMs > 0.05) this.scheduler.recordSlice(this.label, sliceMs, false);
  }
}

/** Shared scheduler for the whole startup path. One queue is
 *  the point: authored merge, texture upload and shader
 *  precompile compete for the same frame budget instead of
 *  each assuming the frame is theirs. */
export const startupScheduler = new StartupScheduler({ budgetMs: 6 });

// ---------------------------------------------------------------------------
// Registered renderer for texture upload staggering
// ---------------------------------------------------------------------------

let registeredRenderer: THREE.WebGLRenderer | null = null;
const registeredUploaded = new WeakSet<THREE.Texture>();

/**
 * Register the renderer once at startup so texture loaders
 * that never see the renderer (textures.ts swaps images into
 * placeholder textures) can still queue GPU upload through
 * the shared budget instead of paying upload plus mip
 * generation inside the first frame that samples the map.
 * authoredAssets registers through setAuthoredStartupRenderer,
 * which main already calls before world construction, so no
 * extra wiring line is needed. Safe to call again with the
 * same renderer; passing null unregisters.
 */
export function registerStartupRenderer(
  renderer: THREE.WebGLRenderer | null
): void {
  registeredRenderer = renderer;
}

export function startupRenderer(): THREE.WebGLRenderer | null {
  return registeredRenderer;
}

/**
 * Queue staggered upload for textures whose image just
 * arrived, through the registered renderer. No renderer
 * registered yet means uploads stay on first use, exactly as
 * before this registry existed. Textures already queued
 * through this path are skipped, so callers may pass a
 * growing set after every load wave.
 */
export function queueStartupTextureUploads(
  textures: Iterable<THREE.Texture>,
  options: TextureUploadOptions = {}
): Promise<{ queued: number; skipped: number }> {
  if (!registeredRenderer) {
    return Promise.resolve({ queued: 0, skipped: 0 });
  }
  return staggerTextureUploads(registeredRenderer, textures, {
    scheduler: options.scheduler,
    priority: options.priority ?? "high",
    label: options.label ?? "texture-upload",
    uploaded: options.uploaded ?? registeredUploaded
  });
}

// ---------------------------------------------------------------------------
// Texture upload staggering
// ---------------------------------------------------------------------------

export interface TextureUploadOptions {
  scheduler?: StartupScheduler;
  priority?: StartupPriority;
  label?: string;
  /** Skip textures already present in this set, and add each
   *  uploaded texture to it. Lets repeated calls with a
   *  growing canonical texture set upload only the new maps. */
  uploaded?: WeakSet<THREE.Texture>;
}

/**
 * Upload textures to the GPU a few per frame through
 * renderer.initTexture, instead of paying every 2048 WebP
 * decode to GPU transfer and mip generation inside the first
 * frame that samples them. One queue entry per texture, so
 * the scheduler budget decides how many land per frame and a
 * single huge map is visible in the long task stats by label.
 * Textures whose image has not arrived yet are skipped; the
 * renderer uploads those on first use as before.
 */
export function staggerTextureUploads(
  renderer: THREE.WebGLRenderer,
  textures: Iterable<THREE.Texture>,
  options: TextureUploadOptions = {}
): Promise<{ queued: number; skipped: number }> {
  const scheduler = options.scheduler ?? startupScheduler;
  const priority = options.priority ?? "high";
  const label = options.label ?? "texture-upload";
  const uploaded = options.uploaded;
  let queued = 0;
  let skipped = 0;
  const jobs: Array<Promise<void>> = [];
  const seen = new Set<THREE.Texture>();
  for (const texture of textures) {
    if (seen.has(texture) || uploaded?.has(texture)) {
      skipped += 1;
      continue;
    }
    seen.add(texture);
    const image = texture.image as
      { width?: number; height?: number } | undefined;
    if (!image || !image.width || !image.height) {
      skipped += 1;
      continue;
    }
    queued += 1;
    jobs.push(scheduler.enqueue(
      `${label}:${texture.name || texture.uuid.slice(0, 8)}`,
      priority,
      () => {
        renderer.initTexture(texture);
        uploaded?.add(texture);
      }
    ));
  }
  return Promise.all(jobs).then(() => ({ queued, skipped }));
}

// ---------------------------------------------------------------------------
// Staged shader precompile
// ---------------------------------------------------------------------------

export interface PrecompileOptions {
  scheduler?: StartupScheduler;
  priority?: StartupPriority;
  label?: string;
  /** Materials per compile batch. compileAsync still runs its
   *  synchronous prepare pass over the whole batch before the
   *  parallel compile wait, so batch size is what bounds the
   *  main thread slice. Default 6. */
  batchSize?: number;
  /** Scene whose lights, fog and environment the programs are
   *  compiled against. Defaults to the scene being scanned. */
  targetScene?: THREE.Scene;
}

interface MaterialRepresentative {
  material: THREE.Material;
  geometry: THREE.BufferGeometry;
  instanced: boolean;
}

/**
 * Collect one representative object per material and object
 * kind in a scene graph. Program variants depend on the
 * material plus instancing and geometry attributes, so the
 * representative reuses the real geometry and material; only
 * the Object3D wrapper is a throwaway. Invisible objects are
 * included on purpose: authored LOD groups start hidden and
 * would otherwise compile on the frame they first show.
 */
export function collectMaterialRepresentatives(
  root: THREE.Object3D
): MaterialRepresentative[] {
  const seen = new Map<string, MaterialRepresentative>();
  root.traverse((node) => {
    if (!(node instanceof THREE.Mesh)) return;
    const instanced = node instanceof THREE.InstancedMesh;
    const materials = Array.isArray(node.material)
      ? node.material : [node.material];
    for (const material of materials) {
      const key = `${material.uuid}|${instanced ? "inst" : "mesh"}|` +
        `${node.geometry.attributes.color ? "color" : "plain"}|` +
        `${node.geometry.attributes.aAuthoredOriginY ? "origin" : "noorigin"}`;
      if (!seen.has(key)) {
        seen.set(key, { material, geometry: node.geometry, instanced });
      }
    }
  });
  return [...seen.values()];
}

/**
 * Precompile scene shaders in budgeted batches during loading
 * instead of one compile burst on the first driving frame.
 * Each batch builds a throwaway scene of representative
 * meshes and calls renderer.compileAsync against the real
 * target scene when the three build provides it, so lights
 * and fog match the programs the game will actually use, and
 * KHR_parallel_shader_compile can finish the link off the
 * critical path. Without compileAsync it falls back to the
 * synchronous compile per batch, still bounded by batchSize.
 *
 * Honest limits: shadow depth programs, post passes and
 * materials that land after this call are not covered. Run it
 * again after authored final, or per wave, for late materials;
 * already compiled programs are a cache hit in three.
 */
export async function precompileStaged(
  renderer: THREE.WebGLRenderer,
  scene: THREE.Object3D,
  camera: THREE.Camera,
  options: PrecompileOptions = {}
): Promise<{ materials: number; batches: number; asyncCompile: boolean }> {
  const scheduler = options.scheduler ?? startupScheduler;
  const priority = options.priority ?? "normal";
  const label = options.label ?? "shader-precompile";
  const batchSize = Math.max(1, Math.floor(options.batchSize ?? 6));
  const targetScene = options.targetScene ??
    (scene instanceof THREE.Scene ? scene : undefined);
  const representatives = collectMaterialRepresentatives(scene);
  const asyncCompile = typeof renderer.compileAsync === "function";
  let batches = 0;
  const jobs: Array<Promise<void>> = [];
  for (let start = 0; start < representatives.length; start += batchSize) {
    const batch = representatives.slice(start, start + batchSize);
    batches += 1;
    const batchIndex = batches;
    jobs.push(scheduler.enqueue(`${label}:${batchIndex}`, priority, async () => {
      const holder = new THREE.Scene();
      for (const rep of batch) {
        const mesh = rep.instanced
          ? new THREE.InstancedMesh(rep.geometry, rep.material, 1)
          : new THREE.Mesh(rep.geometry, rep.material);
        // Frustum culling state does not affect compile, but a
        // representative at the origin with a huge bounding
        // sphere must not be culled out of the compile pass.
        mesh.frustumCulled = false;
        holder.add(mesh);
      }
      if (asyncCompile) {
        await renderer.compileAsync(holder, camera, targetScene ?? null);
      } else {
        renderer.compile(holder, camera, targetScene ?? null);
      }
      holder.clear();
    }));
  }
  await Promise.all(jobs);
  return { materials: representatives.length, batches, asyncCompile };
}
