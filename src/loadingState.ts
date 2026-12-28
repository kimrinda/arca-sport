// Loading gate state machine, kept pure so the stuck ready screen
// can be regression tested without a browser.
//
// Ready means three things and nothing else: circuit textures done,
// authored placement final, and the selected hero car present.
// Authored final lands after wave 3 in world.ts; wave 4 is variant
// refinement that keeps streaming behind the driving scheduler
// budget. Gating entry on wave 4, or on an authored model that only
// one car has, left the bar at 100 percent with a static Circuit
// ready label and no way in. The bar therefore reaches 100 percent
// and the label says Circuit ready only in the ready state.

export interface LoadingSnapshot {
  /** Circuit texture progress, 0 to 100. */
  texturePct: number;
  /** Authored records placed so far. */
  placed: number;
  /** Authored records expected in total. */
  total: number;
  /** Authored placement final, after wave 3. */
  authoredFinal: boolean;
  /** Selected hero car present, authored or settled fallback. */
  heroReady: boolean;
}

export type LoadingPhase =
  | "textures"
  | "placing"
  | "hero"
  | "ready";

export interface LoadingEvaluation {
  pct: number;
  label: string;
  phase: LoadingPhase;
  ready: boolean;
}

export function evaluateLoading(snapshot: LoadingSnapshot): LoadingEvaluation {
  const texturePct = Math.max(0, Math.min(100, Math.round(snapshot.texturePct)));
  const authoredPct = snapshot.authoredFinal ? 100
    : snapshot.total > 0
      ? Math.min(99, Math.round((snapshot.placed / snapshot.total) * 100))
      : 0;
  const ready = texturePct >= 100 && snapshot.authoredFinal && snapshot.heroReady;
  if (ready) {
    return { pct: 100, label: "Circuit ready", phase: "ready", ready: true };
  }
  // Never claim a full bar before the transition can actually fire.
  const pct = Math.min(99, Math.round(texturePct * 0.7 + authoredPct * 0.3));
  if (texturePct < 100) {
    return {
      pct,
      label: `Loading circuit textures ${texturePct}%`,
      phase: "textures",
      ready: false
    };
  }
  if (!snapshot.authoredFinal) {
    return {
      pct,
      label: snapshot.total > 0
        ? `Placing circuit ${snapshot.placed} of ${snapshot.total}`
        : "Placing circuit",
      phase: "placing",
      ready: false
    };
  }
  return { pct, label: "Finishing hero car", phase: "hero", ready: false };
}

/** Identity of the visible progress. Any change counts as progress. */
export function loadingProgressSignature(snapshot: LoadingSnapshot): string {
  return [
    Math.round(snapshot.texturePct),
    snapshot.placed,
    snapshot.total,
    snapshot.authoredFinal ? 1 : 0,
    snapshot.heroReady ? 1 : 0
  ].join(":");
}

export interface LoadingGateState extends LoadingEvaluation {
  /** True once the ready transition has fired. Latched. */
  done: boolean;
  /** Retry is offered only for a genuine no progress stall. */
  retryVisible: boolean;
  /** True after the player accepted the ready click. */
  driving: boolean;
}

/**
 * Stateful gate around evaluateLoading. Feed it snapshots with a
 * clock; it latches ready exactly once, offers retry only after a
 * stall with zero progress, withdraws retry when progress resumes
 * or ready lands, and accepts the ready click only when ready.
 */
export class LoadingGate {
  private readonly stallMs: number;
  private signature = "";
  private lastProgressAt: number;
  private done = false;
  private driving = false;
  private last: LoadingEvaluation = {
    pct: 0, label: "Loading game engine", phase: "textures", ready: false
  };

  constructor(options: { stallMs?: number; startedAt?: number } = {}) {
    this.stallMs = options.stallMs ?? 45000;
    this.lastProgressAt = options.startedAt ?? 0;
  }

  update(snapshot: LoadingSnapshot, now: number): LoadingGateState {
    const evaluation = evaluateLoading(snapshot);
    const signature = loadingProgressSignature(snapshot);
    if (signature !== this.signature) {
      this.signature = signature;
      this.lastProgressAt = now;
    }
    if (evaluation.ready) this.done = true;
    this.last = evaluation;
    return this.state(now);
  }

  state(now: number): LoadingGateState {
    const stalled = !this.done && now - this.lastProgressAt >= this.stallMs;
    return {
      ...this.last,
      pct: this.done ? 100 : this.last.pct,
      label: this.done ? "Circuit ready"
        : stalled ? "Still loading. Slow connection or a stalled asset."
        : this.last.label,
      phase: this.done ? "ready" : this.last.phase,
      ready: this.done,
      done: this.done,
      retryVisible: stalled,
      driving: this.driving
    };
  }

  /** Ready click. Returns true only when it starts driving. */
  acceptReady(): boolean {
    if (!this.done || this.driving) return false;
    this.driving = true;
    return true;
  }
}
