// Mouse look for the chase, hood, cockpit and bumper cameras.
//
// Original implementation. Two layers live in this file:
//
// 1. LookState, a pure state machine with no DOM access. It owns the
//    yaw and pitch offsets relative to whatever base follow yaw the
//    camera rig computed this frame, damps the visible offsets toward
//    the input target, clamps pitch, wraps yaw, and eases back to
//    center after an idle delay while the car is moving. Every input
//    source (locked mouse, drag fallback, touch drag, gamepad right
//    stick) feeds it through a separate method so each source keeps
//    its own scale and sign conventions, and so the whole behavior
//    can be unit tested in Node without a browser.
//
// 2. MouseLookController, the thin DOM shell around LookState. It
//    requests pointer lock from a user gesture, turns the browser
//    Esc exit into a pause callback, falls back to drag look when
//    pointer lock is denied or unsupported, persists the sensitivity
//    and invert Y settings, and binds the settings controls in the
//    garage menu and the pause sheet.
//
// Sign conventions, matched to the existing rig in main.ts where the
// car forward vector is (cos(yaw), sin(yaw)) in the xz plane and the
// chase camera sits at car minus dir(chaseAngle) times distance:
//
// - yawOffset positive means look toward the car right side. The rig
//   adds it to its follow angle, so the camera orbits toward the car
//   left flank while the view direction rotates right. Mouse right,
//   touch drag right and stick right all increase yawOffset.
// - pitchOffset positive means look up. Mouse up (negative
//   movementY), touch drag up and stick up all increase pitchOffset
//   unless invert Y is on, which flips the pitch sign for every
//   source.

export interface LookSettings {
  /** Multiplier on the base radians per pixel. Range 0.2 to 3. */
  sensitivity: number;
  /** Flip the pitch direction for mouse, drag, touch and stick. */
  invertY: boolean;
}

export interface LookTuning {
  /** Radians of yaw per mouse pixel at sensitivity 1. */
  mouseRadPerPixel: number;
  /** Radians per pixel for the drag fallback, before sensitivity. */
  dragRadPerPixel: number;
  /** Radians per pixel for touch drag, before sensitivity. */
  touchRadPerPixel: number;
  /** Yaw radians per second at full right stick deflection. */
  stickYawRadPerSecond: number;
  /** Pitch radians per second at full right stick deflection. */
  stickPitchRadPerSecond: number;
  /** Right stick deadzone, rescaled so travel past it starts at 0. */
  stickDeadzone: number;
  /** Lowest pitch offset, looking down. Negative. */
  pitchMin: number;
  /** Highest pitch offset, looking up. Positive. */
  pitchMax: number;
  /** Exponential damping rate of the visible offsets, per second. */
  dampingRate: number;
  /** Seconds without look input before auto recenter may start. */
  idleDelaySeconds: number;
  /** Exponential auto recenter rate at full speed factor. */
  recenterRate: number;
  /** Speed in m/s below which auto recenter stays off. */
  recenterMinSpeed: number;
  /** Speed in m/s at which auto recenter reaches full rate. */
  recenterFullSpeed: number;
}

export const DEFAULT_LOOK_SETTINGS: LookSettings = {
  sensitivity: 1,
  invertY: false
};

export const DEFAULT_LOOK_TUNING: LookTuning = {
  // 0.0026 rad per pixel is about 0.15 degrees per pixel, so a
  // 600 pixel sweep looks 90 degrees to the side at sensitivity 1.
  mouseRadPerPixel: 0.0026,
  dragRadPerPixel: 0.0032,
  touchRadPerPixel: 0.0038,
  stickYawRadPerSecond: 2.6,
  stickPitchRadPerSecond: 1.7,
  stickDeadzone: 0.14,
  pitchMin: -0.38,
  pitchMax: 0.42,
  dampingRate: 24,
  idleDelaySeconds: 1.6,
  recenterRate: 0.9,
  recenterMinSpeed: 3,
  recenterFullSpeed: 12
};

export const SENSITIVITY_MIN = 0.2;
export const SENSITIVITY_MAX = 3;

export interface LookUpdateOptions {
  /**
   * The rig follow yaw this frame, in radians. Only used to report
   * absoluteYaw. The offsets themselves stay relative, so the rig
   * keeps owning where straight ahead is.
   */
  baseYaw?: number;
  /**
   * Car speed in m/s. Auto recenter fades in between the tuning
   * speeds, so a parked car can be inspected from any angle and a
   * fast car drifts back to the road view. Omit to assume full rate.
   */
  speedMps?: number;
  /**
   * Set false while a drag or touch contact is held still, so auto
   * recenter never fights a held look. Defaults to true.
   */
  allowAutoRecenter?: boolean;
}

export interface LookFrame {
  /** Damped yaw offset to add to the rig follow angle. */
  yawOffset: number;
  /** Damped pitch offset, positive looking up. */
  pitchOffset: number;
  /** baseYaw plus yawOffset, wrapped to minus pi to pi. */
  absoluteYaw: number;
  /** True while the offsets are meaningfully off center. */
  isLooking: boolean;
}

const TAU = Math.PI * 2;

export function clampLook(value: number, min: number, max: number): number {
  return value < min ? min : value > max ? max : value;
}

/** Wrap an angle to the range minus pi to pi. */
export function wrapAngle(angle: number): number {
  let wrapped = angle % TAU;
  if (wrapped > Math.PI) wrapped -= TAU;
  if (wrapped < -Math.PI) wrapped += TAU;
  return wrapped;
}

export function sanitizeLookSettings(
  partial: Partial<LookSettings> | null | undefined
): LookSettings {
  const sensitivity = Number(partial?.sensitivity);
  return {
    sensitivity: Number.isFinite(sensitivity)
      ? clampLook(sensitivity, SENSITIVITY_MIN, SENSITIVITY_MAX)
      : DEFAULT_LOOK_SETTINGS.sensitivity,
    invertY: Boolean(partial?.invertY)
  };
}

/**
 * Pure look state. Feed input deltas as they arrive, call update
 * once per rendered frame, then read yawOffset and pitchOffset.
 * No DOM, no timers, no allocation in update.
 */
export class LookState {
  /** Damped yaw offset in radians, wrapped to minus pi to pi. */
  yaw = 0;
  /** Damped pitch offset in radians, clamped to the tuning range. */
  pitch = 0;
  /** Input target the damped yaw chases, wrapped like yaw. */
  targetYaw = 0;
  /** Input target the damped pitch chases, clamped like pitch. */
  targetPitch = 0;
  /** Seconds since the last nonzero look input. */
  idleSeconds = 0;
  settings: LookSettings;
  readonly tuning: LookTuning;
  private readonly frame: LookFrame = {
    yawOffset: 0,
    pitchOffset: 0,
    absoluteYaw: 0,
    isLooking: false
  };

  constructor(
    settings: Partial<LookSettings> = {},
    tuning: Partial<LookTuning> = {}
  ) {
    this.settings = sanitizeLookSettings(settings);
    this.tuning = { ...DEFAULT_LOOK_TUNING, ...tuning };
  }

  /** True while the damped offsets sit meaningfully off center. */
  get isLooking(): boolean {
    return Math.abs(this.yaw) > 0.02 || Math.abs(this.pitch) > 0.015;
  }

  setSettings(settings: Partial<LookSettings>): LookSettings {
    this.settings = sanitizeLookSettings({ ...this.settings, ...settings });
    return this.settings;
  }

  /** Locked mouse movement. movementY is positive moving down. */
  addMouseDelta(movementX: number, movementY: number): void {
    this.addPixelDelta(movementX, movementY, this.tuning.mouseRadPerPixel);
  }

  /** Drag fallback movement in client pixels, same signs as mouse. */
  addDragDelta(deltaX: number, deltaY: number): void {
    this.addPixelDelta(deltaX, deltaY, this.tuning.dragRadPerPixel);
  }

  /**
   * Touch drag movement in client pixels. Kept separate from the
   * mouse and drag feeds because touch gets its own scale: a finger
   * sweep is shorter than a mouse sweep for the same look angle.
   */
  addTouchDelta(deltaX: number, deltaY: number): void {
    this.addPixelDelta(deltaX, deltaY, this.tuning.touchRadPerPixel);
  }

  /**
   * Gamepad right stick, axes in the range minus 1 to 1 with Y
   * positive pushing down, sampled once per frame with the frame
   * delta. Deadzone is rescaled and the curve stays near linear.
   */
  addStick(axisX: number, axisY: number, dt: number): void {
    if (!(dt > 0)) return;
    const x = this.shapeStick(axisX);
    const y = this.shapeStick(axisY);
    if (x === 0 && y === 0) return;
    const pitchSign = this.settings.invertY ? 1 : -1;
    this.targetYaw = wrapAngle(
      this.targetYaw + x * this.tuning.stickYawRadPerSecond * dt
    );
    this.targetPitch = clampLook(
      this.targetPitch +
        pitchSign * y * this.tuning.stickPitchRadPerSecond * dt,
      this.tuning.pitchMin,
      this.tuning.pitchMax
    );
    this.idleSeconds = 0;
  }

  /**
   * Ease back to center. The target zeroes immediately and the
   * damped offsets follow, so the return reads as a quick swing
   * rather than a cut. Pass snap to zero everything at once, for
   * respawn, camera mode changes and run resets.
   */
  recenter(snap = false): void {
    this.targetYaw = 0;
    this.targetPitch = 0;
    if (snap) {
      this.yaw = 0;
      this.pitch = 0;
    }
    // A deliberate recenter counts as input, so auto recenter does
    // not need to run again right behind it.
    this.idleSeconds = 0;
  }

  /**
   * Advance damping and idle auto recenter by dt seconds and return
   * a reused frame snapshot. The same object comes back every call,
   * so read the numbers out instead of holding the reference.
   */
  update(dt: number, options: LookUpdateOptions = {}): LookFrame {
    const step = clampLook(Number.isFinite(dt) ? dt : 0, 0, 0.1);
    this.idleSeconds += step;

    if (
      options.allowAutoRecenter !== false &&
      this.idleSeconds >= this.tuning.idleDelaySeconds &&
      (this.targetYaw !== 0 || this.targetPitch !== 0)
    ) {
      const speedFactor =
        options.speedMps === undefined
          ? 1
          : clampLook(
              (options.speedMps - this.tuning.recenterMinSpeed) /
                Math.max(
                  0.001,
                  this.tuning.recenterFullSpeed -
                    this.tuning.recenterMinSpeed
                ),
              0,
              1
            );
      if (speedFactor > 0) {
        const keep = Math.exp(
          -this.tuning.recenterRate * speedFactor * step
        );
        this.targetYaw *= keep;
        this.targetPitch *= keep;
        if (Math.abs(this.targetYaw) < 0.001) this.targetYaw = 0;
        if (Math.abs(this.targetPitch) < 0.001) this.targetPitch = 0;
      }
    }

    const blend = 1 - Math.exp(-this.tuning.dampingRate * step);
    // Shortest angular path, so looking across the pi seam or
    // recentering from a full look back never spins the long way.
    this.yaw = wrapAngle(
      this.yaw + wrapAngle(this.targetYaw - this.yaw) * blend
    );
    this.pitch += (this.targetPitch - this.pitch) * blend;
    if (this.targetYaw === 0 && Math.abs(this.yaw) < 0.0005) this.yaw = 0;
    if (this.targetPitch === 0 && Math.abs(this.pitch) < 0.0005) {
      this.pitch = 0;
    }

    this.frame.yawOffset = this.yaw;
    this.frame.pitchOffset = this.pitch;
    this.frame.absoluteYaw = wrapAngle((options.baseYaw ?? 0) + this.yaw);
    this.frame.isLooking = this.isLooking;
    return this.frame;
  }

  private addPixelDelta(
    deltaX: number,
    deltaY: number,
    radPerPixel: number
  ): void {
    if (!Number.isFinite(deltaX) || !Number.isFinite(deltaY)) return;
    if (deltaX === 0 && deltaY === 0) return;
    const scale = radPerPixel * this.settings.sensitivity;
    const pitchSign = this.settings.invertY ? 1 : -1;
    this.targetYaw = wrapAngle(this.targetYaw + deltaX * scale);
    this.targetPitch = clampLook(
      this.targetPitch + pitchSign * deltaY * scale,
      this.tuning.pitchMin,
      this.tuning.pitchMax
    );
    this.idleSeconds = 0;
  }

  private shapeStick(axis: number): number {
    if (!Number.isFinite(axis)) return 0;
    const magnitude = Math.abs(axis);
    if (magnitude <= this.tuning.stickDeadzone) return 0;
    const past = clampLook(
      (magnitude - this.tuning.stickDeadzone) /
        (1 - this.tuning.stickDeadzone),
      0,
      1
    );
    return Math.sign(axis) * Math.pow(past, 1.15);
  }
}

export interface ChaseLookOffsets {
  /** Add to the rig follow angle for the camera orbit position. */
  orbitYawOffset: number;
  /** Add to the rig look angle for the look target direction. */
  lookYawOffset: number;
  /** Add to the camera height. Negative while looking up. */
  cameraHeightOffset: number;
  /** Add to the look target height. Positive while looking up. */
  targetHeightOffset: number;
}

/**
 * Pure geometry for applying a LookFrame to the anchored chase rig.
 * Pitch is split between camera and target so the camera to target
 * elevation angle equals pitchOffset exactly: the height difference
 * is tan(pitch) times distance plus lookAhead over the same
 * horizontal span. The existing ground clamp in the rig still wins
 * when a strong look up would push the camera under the road, which
 * simply softens the achieved pitch instead of clipping the ground.
 */
export function chaseLookOffsets(
  frame: Pick<LookFrame, "yawOffset" | "pitchOffset">,
  distance: number,
  lookAhead: number
): ChaseLookOffsets {
  const tanPitch = Math.tan(frame.pitchOffset);
  return {
    orbitYawOffset: frame.yawOffset,
    lookYawOffset: frame.yawOffset,
    cameraHeightOffset: -tanPitch * Math.max(0, distance),
    targetHeightOffset: tanPitch * Math.max(0, lookAhead)
  };
}

/* ------------------------------------------------------------------ */
/* DOM controller                                                      */
/* ------------------------------------------------------------------ */

export type MouseLookState =
  | "unlocked"
  | "locking"
  | "locked"
  | "drag"
  | "unsupported";

export type MouseLookExitReason = "pause" | "menu" | "results" | "manual";

export interface MouseLookStorage {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

export interface MouseLookCallbacks {
  /**
   * The player asked to pause from inside look: the browser exited
   * pointer lock on Esc, or Escape was pressed in drag fallback
   * when handleEscapeKey is on. Wire this to the pause flow. It is
   * never fired for exits the game requested itself through
   * exitLock, so pause, menu and results transitions stay clean.
   */
  onPauseRequest?: () => void;
  /** Lock state changed. Fires after body class and state settle. */
  onLockChange?: (locked: boolean, state: MouseLookState) => void;
  /**
   * Pointer lock was denied, errored or is unsupported, and drag
   * look is now armed for the rest of the drive. Fires once per
   * drive session, not per drag.
   */
  onFallback?: (error: unknown) => void;
  /** Sensitivity or invert Y changed, from UI or from code. */
  onSettingsChange?: (settings: LookSettings) => void;
  /** The recenter key was pressed while driving. */
  onRecenter?: () => void;
}

export interface MouseLookOptions extends MouseLookCallbacks {
  /** Element that receives pointer lock and drag or touch look. */
  element: HTMLElement;
  /** Initial settings, overriding anything in storage. */
  settings?: Partial<LookSettings>;
  tuning?: Partial<LookTuning>;
  /**
   * KeyboardEvent code for recenter. Default KeyR. Set to null to
   * disable the built in key and drive recenter from game code.
   */
  recenterKey?: string | null;
  /**
   * Also turn Escape keydown into onPauseRequest while unlocked.
   * Default false: while locked the browser consumes Esc and the
   * lock exit already reports the pause, and the game level Escape
   * handler owns the unlocked case. Turn this on only if that
   * handler is removed, or one press will pause and resume at once.
   */
  handleEscapeKey?: boolean;
  /** Wire touch drag on the element into the touch feed. Default true. */
  enableTouchDrag?: boolean;
  /** Storage backend. Defaults to window.localStorage when present. */
  storage?: MouseLookStorage | null;
  /** Persist settings on change. Default true. */
  persistSettings?: boolean;
}

export const MOUSE_SENSITIVITY_KEY = "arca-sport-mouse-sensitivity";
export const MOUSE_INVERT_Y_KEY = "arca-sport-mouse-invert-y";

function defaultStorage(): MouseLookStorage | null {
  try {
    return typeof window !== "undefined" ? window.localStorage : null;
  } catch {
    return null;
  }
}

export function loadLookSettings(
  storage: MouseLookStorage | null = defaultStorage()
): LookSettings {
  if (!storage) return { ...DEFAULT_LOOK_SETTINGS };
  try {
    const rawSensitivity = storage.getItem(MOUSE_SENSITIVITY_KEY);
    return sanitizeLookSettings({
      sensitivity:
        rawSensitivity === null ? undefined : Number(rawSensitivity),
      invertY: storage.getItem(MOUSE_INVERT_Y_KEY) === "1"
    });
  } catch {
    return { ...DEFAULT_LOOK_SETTINGS };
  }
}

export function saveLookSettings(
  settings: LookSettings,
  storage: MouseLookStorage | null = defaultStorage()
): void {
  if (!storage) return;
  try {
    storage.setItem(MOUSE_SENSITIVITY_KEY, String(settings.sensitivity));
    storage.setItem(MOUSE_INVERT_Y_KEY, settings.invertY ? "1" : "0");
  } catch {
    // Storage can be full or blocked. Look still works this session.
  }
}

/**
 * Pointer lock shell around LookState.
 *
 * Lifecycle the game drives:
 * - construct once, attach once.
 * - setDriving(true) when a run starts, then requestLock() from the
 *   same click gesture that started the run, before any await, so
 *   the browser still counts it as user activation.
 * - exitLock("pause" | "menu" | "results") on those transitions,
 *   plus setDriving(false) when leaving the run for good.
 * - update(dt, options) once per frame while playing or paused,
 *   then apply the returned offsets in the camera rig.
 */
export class MouseLookController {
  readonly look: LookState;
  private readonly element: HTMLElement;
  private readonly callbacks: MouseLookCallbacks;
  private readonly recenterKey: string | null;
  private readonly handleEscapeKey: boolean;
  private readonly enableTouchDrag: boolean;
  private readonly storage: MouseLookStorage | null;
  private readonly persistSettings: boolean;

  private attached = false;
  private driving = false;
  private stateValue: MouseLookState = "unlocked";
  private intentionalExit = false;
  private fallbackArmed = false;
  private fallbackReported = false;
  private dragPointerId: number | null = null;
  private touchPointerId: number | null = null;
  private lastDragX = 0;
  private lastDragY = 0;
  private lastTouchX = 0;
  private lastTouchY = 0;
  private settingsInputs: HTMLInputElement[] = [];
  private invertInputs: HTMLInputElement[] = [];
  private settingsLabels: HTMLElement[] = [];

  constructor(options: MouseLookOptions) {
    this.element = options.element;
    this.callbacks = {
      onPauseRequest: options.onPauseRequest,
      onLockChange: options.onLockChange,
      onFallback: options.onFallback,
      onSettingsChange: options.onSettingsChange,
      onRecenter: options.onRecenter
    };
    this.recenterKey =
      options.recenterKey === undefined ? "KeyR" : options.recenterKey;
    this.handleEscapeKey = Boolean(options.handleEscapeKey);
    this.enableTouchDrag = options.enableTouchDrag !== false;
    this.storage =
      options.storage === undefined ? defaultStorage() : options.storage;
    this.persistSettings = options.persistSettings !== false;
    const stored = loadLookSettings(this.storage);
    this.look = new LookState(
      { ...stored, ...options.settings },
      options.tuning
    );
  }

  get state(): MouseLookState {
    return this.stateValue;
  }

  get isLocked(): boolean {
    return this.stateValue === "locked";
  }

  get isDriving(): boolean {
    return this.driving;
  }

  /** True while a drag or touch contact is held on the element. */
  get isHoldingLook(): boolean {
    return this.dragPointerId !== null || this.touchPointerId !== null;
  }

  get settings(): LookSettings {
    return { ...this.look.settings };
  }

  attach(): void {
    if (this.attached) return;
    this.attached = true;
    document.addEventListener("pointerlockchange", this.onLockChangeEvent);
    document.addEventListener("pointerlockerror", this.onLockErrorEvent);
    document.addEventListener("mousemove", this.onMouseMove);
    window.addEventListener("keydown", this.onKeyDown);
    this.element.addEventListener("pointerdown", this.onPointerDown);
    window.addEventListener("pointermove", this.onPointerMove);
    window.addEventListener("pointerup", this.onPointerUp);
    window.addEventListener("pointercancel", this.onPointerUp);
  }

  dispose(): void {
    if (!this.attached) return;
    this.attached = false;
    document.removeEventListener("pointerlockchange", this.onLockChangeEvent);
    document.removeEventListener("pointerlockerror", this.onLockErrorEvent);
    document.removeEventListener("mousemove", this.onMouseMove);
    window.removeEventListener("keydown", this.onKeyDown);
    this.element.removeEventListener("pointerdown", this.onPointerDown);
    window.removeEventListener("pointermove", this.onPointerMove);
    window.removeEventListener("pointerup", this.onPointerUp);
    window.removeEventListener("pointercancel", this.onPointerUp);
    this.exitLock("manual");
    this.setDriving(false);
  }

  /**
   * Mark whether a run is on screen. Input feeds and the recenter
   * key only act while driving, so menu orbit drag and garage keys
   * never fight look. Leaving the drive also drops any held drag.
   */
  setDriving(driving: boolean): void {
    this.driving = driving;
    if (!driving) {
      this.dragPointerId = null;
      this.touchPointerId = null;
      this.fallbackArmed = false;
      this.fallbackReported = false;
      if (this.stateValue === "drag") this.setState("unlocked");
    }
    this.syncBodyClass();
  }

  /**
   * Ask for pointer lock. Call synchronously inside the Drive,
   * Resume or canvas click gesture. Resolves true when lock was
   * granted, false when the browser denied it or pointer lock is
   * unsupported, in which case drag look is armed instead. Safe to
   * call when already locked or already locking.
   */
  async requestLock(): Promise<boolean> {
    if (this.isLocked) return true;
    if (this.stateValue === "locking") return false;
    const request = this.element.requestPointerLock as
      | ((options?: { unadjustedMovement?: boolean }) => Promise<void> | void)
      | undefined;
    if (typeof request !== "function") {
      this.armFallback(new Error("Pointer lock is not supported"));
      return false;
    }
    this.setState("locking");
    try {
      // Unadjusted movement skips OS pointer acceleration where the
      // browser supports it. Some browsers reject the option object
      // outright, so fall back to a plain request before giving up.
      try {
        await request.call(this.element, { unadjustedMovement: true });
      } catch {
        await request.call(this.element);
      }
    } catch (error) {
      // Denied, or the post Esc relock cooldown is still running.
      // Drag look covers this drive until the next successful lock.
      this.armFallback(error);
      return false;
    }
    // Older browsers resolve nothing and report through the change
    // event, which may land after this promise. Trust the event for
    // the locked state and report success optimistically here.
    if (document.pointerLockElement === this.element) {
      this.setState("locked");
    }
    return true;
  }

  /**
   * Release pointer lock because the game is showing pause, menu or
   * results, or for any other game side reason. The resulting lock
   * exit is marked intentional, so it never bounces back as an Esc
   * pause request.
   */
  exitLock(_reason: MouseLookExitReason = "manual"): void {
    this.dragPointerId = null;
    this.touchPointerId = null;
    if (document.pointerLockElement === this.element) {
      this.intentionalExit = true;
      document.exitPointerLock();
    } else if (this.stateValue !== "unsupported") {
      this.setState(this.fallbackArmed ? "drag" : "unlocked");
    }
    this.syncBodyClass();
  }

  /** Feed gamepad right stick axes for this frame. See LookState. */
  feedStick(axisX: number, axisY: number, dt: number): void {
    if (!this.driving) return;
    this.look.addStick(axisX, axisY, dt);
  }

  /**
   * Feed a touch drag delta from game code, for touch surfaces the
   * controller does not own. Deltas the controller captures itself
   * already go through this same feed.
   */
  feedTouchDelta(deltaX: number, deltaY: number): void {
    if (!this.driving) return;
    this.look.addTouchDelta(deltaX, deltaY);
  }

  /** Recenter the view. Snap for respawn and camera changes. */
  recenter(snap = false): void {
    this.look.recenter(snap);
  }

  setSensitivity(sensitivity: number): void {
    this.applySettings({ sensitivity });
  }

  setInvertY(invertY: boolean): void {
    this.applySettings({ invertY });
  }

  /**
   * Bind every settings control under root. Sensitivity sliders
   * carry data-mouse-sensitivity, invert checkboxes carry
   * data-mouse-invert-y and value readouts carry
   * data-mouse-sensitivity-value. All copies stay in sync, so the
   * garage menu and pause sheet can both host the controls.
   */
  bindSettingsUI(root: ParentNode = document): void {
    for (const input of this.settingsInputs) {
      input.removeEventListener("input", this.onSensitivityInput);
    }
    for (const input of this.invertInputs) {
      input.removeEventListener("change", this.onInvertInput);
    }
    this.settingsInputs = Array.from(
      root.querySelectorAll<HTMLInputElement>("[data-mouse-sensitivity]")
    );
    this.invertInputs = Array.from(
      root.querySelectorAll<HTMLInputElement>("[data-mouse-invert-y]")
    );
    this.settingsLabels = Array.from(
      root.querySelectorAll<HTMLElement>("[data-mouse-sensitivity-value]")
    );
    for (const input of this.settingsInputs) {
      input.addEventListener("input", this.onSensitivityInput);
    }
    for (const input of this.invertInputs) {
      input.addEventListener("change", this.onInvertInput);
    }
    this.syncSettingsUI();
  }

  /**
   * Advance the look state for one frame. Auto recenter is held off
   * while a drag or touch contact is down, on top of whatever the
   * caller passes.
   */
  update(dt: number, options: LookUpdateOptions = {}): LookFrame {
    return this.look.update(dt, {
      ...options,
      allowAutoRecenter:
        options.allowAutoRecenter !== false && !this.isHoldingLook
    });
  }

  private applySettings(partial: Partial<LookSettings>): void {
    const next = this.look.setSettings(partial);
    if (this.persistSettings) saveLookSettings(next, this.storage);
    this.syncSettingsUI();
    this.callbacks.onSettingsChange?.({ ...next });
  }

  private syncSettingsUI(): void {
    const { sensitivity, invertY } = this.look.settings;
    for (const input of this.settingsInputs) {
      input.value = String(sensitivity);
    }
    for (const input of this.invertInputs) {
      input.checked = invertY;
    }
    for (const label of this.settingsLabels) {
      label.textContent = sensitivity.toFixed(2) + "x";
    }
  }

  private setState(next: MouseLookState): void {
    if (this.stateValue === next) {
      this.syncBodyClass();
      return;
    }
    this.stateValue = next;
    this.syncBodyClass();
    this.callbacks.onLockChange?.(this.isLocked, next);
  }

  private syncBodyClass(): void {
    document.body.classList.toggle(
      "driving-locked",
      this.driving && this.isLocked
    );
    document.body.classList.toggle(
      "driving-dragging",
      this.driving && this.dragPointerId !== null
    );
  }

  private armFallback(error: unknown): void {
    this.fallbackArmed = true;
    this.setState(
      typeof this.element.requestPointerLock === "function"
        ? "drag"
        : "unsupported"
    );
    if (!this.fallbackReported) {
      this.fallbackReported = true;
      this.callbacks.onFallback?.(error);
    }
  }

  private onLockChangeEvent = (): void => {
    const locked = document.pointerLockElement === this.element;
    if (locked) {
      this.intentionalExit = false;
      this.fallbackArmed = false;
      this.fallbackReported = false;
      this.setState("locked");
      // A lock that lands after the game already left the drive,
      // for example pause pressed while the request was in flight,
      // must not trap the cursor over a menu.
      if (!this.driving) this.exitLock("manual");
      return;
    }
    const wasLocked = this.stateValue === "locked" || this.stateValue === "locking";
    this.setState(this.fallbackArmed ? "drag" : "unlocked");
    if (this.intentionalExit) {
      this.intentionalExit = false;
      return;
    }
    // The browser took the lock away while driving and the game did
    // not ask for it. That is the Esc pause path. It can also fire
    // for focus loss, which deserves the same pause.
    if (wasLocked && this.driving) {
      this.callbacks.onPauseRequest?.();
    }
  };

  private onLockErrorEvent = (): void => {
    this.armFallback(new Error("Pointer lock error"));
  };

  private onMouseMove = (event: MouseEvent): void => {
    if (!this.driving || !this.isLocked) return;
    this.look.addMouseDelta(event.movementX, event.movementY);
  };

  private onKeyDown = (event: KeyboardEvent): void => {
    if (!this.driving || event.repeat) return;
    // Shift plus the recenter key stays free for game bindings such
    // as Shift R restart, so only the plain key recenters.
    if (
      this.recenterKey !== null &&
      event.code === this.recenterKey &&
      !event.shiftKey
    ) {
      this.look.recenter();
      this.callbacks.onRecenter?.();
      return;
    }
    if (
      this.handleEscapeKey &&
      event.code === "Escape" &&
      !this.isLocked
    ) {
      this.callbacks.onPauseRequest?.();
    }
  };

  private onPointerDown = (event: PointerEvent): void => {
    if (!this.driving) return;
    if (event.pointerType === "touch") {
      if (!this.enableTouchDrag || this.touchPointerId !== null) return;
      this.touchPointerId = event.pointerId;
      this.lastTouchX = event.clientX;
      this.lastTouchY = event.clientY;
      return;
    }
    if (event.pointerType !== "mouse" && event.pointerType !== "pen") return;
    if (this.isLocked || this.stateValue === "locking") return;
    if (this.fallbackArmed) {
      // Drag look: only the primary button, tracked by pointer id
      // so a second contact never steals the look.
      if (event.button !== 0 || this.dragPointerId !== null) return;
      this.dragPointerId = event.pointerId;
      this.lastDragX = event.clientX;
      this.lastDragY = event.clientY;
      this.syncBodyClass();
      return;
    }
    // Unlocked with no fallback armed means the player clicked the
    // road to get back in. That click is a fresh gesture, so it can
    // request lock again.
    if (event.button === 0) void this.requestLock();
  };

  private onPointerMove = (event: PointerEvent): void => {
    if (!this.driving) return;
    if (event.pointerId === this.touchPointerId) {
      this.look.addTouchDelta(
        event.clientX - this.lastTouchX,
        event.clientY - this.lastTouchY
      );
      this.lastTouchX = event.clientX;
      this.lastTouchY = event.clientY;
      return;
    }
    if (event.pointerId === this.dragPointerId) {
      this.look.addDragDelta(
        event.clientX - this.lastDragX,
        event.clientY - this.lastDragY
      );
      this.lastDragX = event.clientX;
      this.lastDragY = event.clientY;
    }
  };

  private onPointerUp = (event: PointerEvent): void => {
    if (event.pointerId === this.touchPointerId) {
      this.touchPointerId = null;
    }
    if (event.pointerId === this.dragPointerId) {
      this.dragPointerId = null;
      this.syncBodyClass();
    }
  };

  private onSensitivityInput = (event: Event): void => {
    const input = event.currentTarget as HTMLInputElement;
    this.applySettings({ sensitivity: Number(input.value) });
  };

  private onInvertInput = (event: Event): void => {
    const input = event.currentTarget as HTMLInputElement;
    this.applySettings({ invertY: input.checked });
  };
}
