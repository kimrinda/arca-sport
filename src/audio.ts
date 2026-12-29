import type { CarState } from "./sim/car.js";
import { getCarSpec, type CarSpec } from "./sim/cars.js";
import { DEFAULT_AUDIO_VOLUMES, type AudioVolumes } from "./volumes.js";

export type { AudioVolumes } from "./volumes.js";

// Original state driven synth audio. No audio files, no samples.
//
// The engine is a layered harmonic voice, not one static oscillator:
// half order, firing order, and upper orders track RPM, their gains and
// the exhaust brightness track estimated load, a pulse modulator chops
// the exhaust at the firing rate, and separate noise layers carry
// intake, exhaust breath, turbo, tire, wind, and road. Lift off opens
// an overrun state with burble and afterfire, gear changes cut the
// engine bus briefly, and a glue compressor plus a fast limiter keep
// the stack safe at full load.
//
// Parameter mapping from sim state (see update):
//   firingHz   rpm / 60 * cylinders / 2 * spec.audioPitch
//   load       the sim engineLoad passed as throttle, already pedal
//              through the torque band, dipped through the shift
//              envelope, and lifted by nitro. Audio must not shape
//              it a second time or every dip and hump doubles.
//   overrun    throttle near zero while rpm and speed stay high
//   spool      turbo state with its own attack and release rates
//   tire       state.skid, state.wheelSlip, state.slipAngle, surface
//   wind, road speed squared and surface coarseness
//   events     gear change, lift off, state.exhaustPop, shiftTimer
//
// Every continuous parameter moves with setTargetAtTime so frame rate
// updates never zipper. Event envelopes live on their own gain nodes
// so they never fight the per frame targets.

interface HarmonicVoice {
  osc: OscillatorNode;
  gain: GainNode;
  order: number;
}

const clamp = (value: number, min: number, max: number) =>
  Math.max(min, Math.min(max, value));
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

/** Surface sound staging fed from the surface grammar in
 *  render/tireEffects.ts (SURFACE_GRAMMAR[kind].audio) plus the live
 *  spray intensity from TireEffectsSystem.stats. Plain numbers only, so
 *  audio never imports the renderer. Feed it every frame or on surface
 *  change; pass null to return to the built in loose surface staging.
 *  When set, squeal and rumble replace the old heuristics outright
 *  instead of stacking on top of them. */
export interface SurfaceSoundParams {
  /** Absolute squeal factor: asphalt 1, loose surfaces near zero. */
  squeal: number;
  /** Multiplier on scrub level. */
  scrub: number;
  /** Road rumble multiplier against the asphalt base level. */
  rumble: number;
  /** Scrub band centre in Hz, 0 keeps automatic staging. */
  scrubHz: number;
  /** Stone and clod patter amount 0 to 1. */
  patter: number;
  /** Live thrown material intensity 0 to 1, scales patter. */
  sprayIntensity?: number;
}


/** Dual tone horn chord, Hz. Sawtooth low tone plus square blend
 *  high tone through a warm lowpass, the classic Japanese twin horn. */
export const HORN_FREQUENCIES: readonly [number, number] = [400, 500];

/** Per car engine voice profile, derived only from spec fields that
 *  already exist (id, cylinders, turbo, audioPitch, audioRoughness,
 *  exhaustCrackle). Layer gains scale the three RPM mapped layers:
 *  low combustion pulse, mid intake roar, high exhaust scream. */
export interface EngineProfile {
  low: number;
  mid: number;
  high: number;
  intake: number;
  /** Turbo whistle level, 0 on the naturally aspirated car. */
  turboWhistle: number;
  /** True for compressor surge flutter cars, false for BOV hiss. */
  flutter: boolean;
  /** Exponent on rpmNorm for the high layer scream. */
  screamExponent: number;
}

export function engineProfileForSpec(
  spec: Pick<CarSpec, "id" | "cylinders" | "turbo" | "audioPitch" | "audioRoughness" | "exhaustCrackle">
): EngineProfile {
  if (!spec.turbo) {
    // Naturally aspirated high cylinder screamer (Toro V12):
    // thin low end, huge high layer, no whistle, no flutter.
    return {
      low: 0.78, mid: 1.0, high: 1.55, intake: 1.12,
      turboWhistle: 0, flutter: false, screamExponent: 1.6
    };
  }
  if (spec.id === "sakura-rz") {
    // Turbo inline six drift coupe: singing metallic mid and high,
    // classic compressor surge flutter on lift.
    return {
      low: 0.9, mid: 1.28, high: 1.3, intake: 1.05,
      turboWhistle: 1.0, flutter: true, screamExponent: 2.0
    };
  }
  if (spec.id === "kaze-gt") {
    // Twin turbo V6 GT: deep throaty low layer, crisp twin whistle,
    // flutter on lift.
    return {
      low: 1.28, mid: 1.0, high: 0.92, intake: 0.95,
      turboWhistle: 1.18, flutter: true, screamExponent: 2.2
    };
  }
  if (spec.id === "mistral-w16" || spec.cylinders >= 12) {
    // Quad turbo W16 hyper GT: heavy turbine bass roar, jet air
    // rush whistle, smooth BOV hiss instead of flutter.
    return {
      low: 1.38, mid: 1.08, high: 1.0, intake: 1.15,
      turboWhistle: 1.3, flutter: false, screamExponent: 2.1
    };
  }
  // Any other turbo car: balanced layers, BOV hiss.
  return {
    low: 1.02, mid: 1.12, high: 1.06, intake: 1.0,
    turboWhistle: 0.9, flutter: false, screamExponent: 2.0
  };
}

/** Hard cut rev limiter gate at phase01 of the stutter cycle.
 *  Ignition cut floor, not a gentle dip: tat tat tat. Pure. */
export function limiterGate(phase01: number): number {
  const phase = phase01 - Math.floor(phase01);
  return phase < 0.52 ? 0.14 : 1;
}

/** Turbo flutter chirp plan: count, spacing seconds, start and end
 *  band Hz. Five to seven descending chirps at 14 to 18 Hz. Pure. */
export function flutterPlan(strength: number): {
  chirps: number; spacing: number; startHz: number; endHz: number;
} {
  const s = clamp(strength, 0, 1);
  return {
    chirps: 5 + Math.round(s * 2),
    spacing: 1 / (14 + s * 4),
    startHz: 3200 + s * 700,
    endHz: 1500 + s * 500
  };
}

/** Free rev RPM integration with inertia. Throttle 1 climbs to the
 *  limiter, throttle 0 falls to idle, the limiter itself bounces the
 *  needle down so holding G tat tat tats instead of pinning. Pure:
 *  returns [nextRpm, hitLimiter]. */
/**
 * Slapback send level for an afterfire strength. Only loud bangs
 * above 0.65 echo off the touge walls; crackle stays dry so a
 * burble series does not wash into reverb. Pure.
 */
export function slapbackSendLevel(strength: number): number {
  const s = clamp(strength, 0, 1.45);
  return s > 0.65 ? Math.min(1, (s - 0.65) * 1.6) : 0;
}

/**
 * Free rev voice is a parked or neutral feature. Rolling at speed
 * the sim RPM owns the voice, or holding G mid corner would
 * disconnect engine sound from the car. Pure.
 */
export function freeRevAudible(
  active: boolean,
  running: boolean,
  speed: number
): boolean {
  return active && (!running || Math.abs(speed) < 2.5);
}

/**
 * Gain of one harmonic order in the three layer engine voice.
 * Orders 0.5 and 1 are the low combustion pulse at firing
 * frequency, 1.5 and 2 the mid intake roar, 3, 4 and 6 the high
 * exhaust scream scaled by rpmNorm to the profile exponent.
 * Pure, so per car layer balance is testable without a graph.
 */
export function engineOrderGain(
  profile: EngineProfile,
  order: number,
  rpmNorm: number,
  load: number,
  overrun: number,
  roughness: number
): number {
  const r = clamp(rpmNorm, 0, 1);
  const scream = Math.pow(r, profile.screamExponent);
  switch (order) {
    case 0.5: return profile.low *
      (0.58 * (1 - 0.42 * r) * (0.55 + 0.45 * load) + overrun * 0.14);
    case 1: return profile.low * (0.5 + 0.34 * load + overrun * 0.1);
    case 1.5: return profile.mid *
      ((0.05 + 0.22 * roughness) * (0.35 + 0.65 * load) * (1 - 0.3 * r)
        + overrun * 0.16);
    case 2: return profile.mid *
      (0.16 + 0.44 * load * (0.35 + 0.65 * r) + 0.06 * r);
    case 3: return profile.high * (0.04 + 0.29 * load * r + 0.07 * r);
    case 4: return profile.high * (0.015 + 0.19 * load * Math.pow(r, 1.5));
    default: return profile.high * (0.008 + 0.09 * load * scream);
  }
}

export function freeRevStep(
  rpm: number,
  throttle: number,
  idleRpm: number,
  redline: number,
  dt: number
): [number, boolean] {
  const step = clamp(dt, 0.001, 0.1);
  const target = idleRpm + clamp(throttle, 0, 1) * (redline - idleRpm);
  const rate = target > rpm ? 5.2 : 3.1;
  let next = rpm + (target - rpm) * (1 - Math.exp(-step * rate));
  let hitLimiter = false;
  if (next >= redline * 0.995 && throttle > 0.6) {
    next = redline * 0.93;
    hitLimiter = true;
  }
  return [clamp(next, idleRpm * 0.85, redline), hitLimiter];
}

export class SynthAudio {
  private context: AudioContext | null = null;
  private master: GainNode | null = null;
  private engineBus: GainNode | null = null;
  private exhaustBus: GainNode | null = null;
  private tireBus: GainNode | null = null;
  private ambienceBus: GainNode | null = null;
  private brakeHissGain: GainNode | null = null;
  volumes: AudioVolumes = { ...DEFAULT_AUDIO_VOLUMES };
  private spaceSend: GainNode | null = null;
  private slapSend: GainNode | null = null;
  private hornNodes: {
    oscLow: OscillatorNode;
    oscHigh: OscillatorNode;
    gain: GainNode;
    cleanup: AudioNode[];
  } | null = null;
  private profile: EngineProfile = engineProfileForSpec(getCarSpec());
  private hornHeld = false;
  private turboOsc2: OscillatorNode | null = null;
  private turboGain2: GainNode | null = null;
  private nitroNoiseGain: GainNode | null = null;
  private nitroNoiseFilter: BiquadFilterNode | null = null;
  private nitroHumOsc: OscillatorNode | null = null;
  private nitroHumGain: GainNode | null = null;
  private nitroLatch: boolean | null = null;
  private nitroLevel = 0;
  private wasNitro = false;
  private freeRevActive = false;
  private freeRevThrottle = 1;
  private freeRevRpm = 0;
  private freeRevLimiterPops = 0;
  private whiteBuffer: AudioBuffer | null = null;
  private softBuffer: AudioBuffer | null = null;

  private harmonics: HarmonicVoice[] = [];
  private driveGain: GainNode | null = null;
  private exhaustFilter: BiquadFilterNode | null = null;
  private exhaustPeak: BiquadFilterNode | null = null;
  private pulseOsc: OscillatorNode | null = null;
  private pulseDepth: GainNode | null = null;
  private pulseGain: GainNode | null = null;
  private engineGain: GainNode | null = null;
  private shiftGain: GainNode | null = null;
  private limiterGain: GainNode | null = null;
  private exhaustNoiseGain: GainNode | null = null;
  private exhaustNoiseFilter: BiquadFilterNode | null = null;
  private intakeGain: GainNode | null = null;
  private intakeFilter: BiquadFilterNode | null = null;
  private turboOsc: OscillatorNode | null = null;
  private turboGain: GainNode | null = null;
  private tireSquealGain: GainNode | null = null;
  private tireSquealFilter: BiquadFilterNode | null = null;
  private tireScrubGain: GainNode | null = null;
  private tireScrubFilter: BiquadFilterNode | null = null;
  private tirePan: StereoPannerNode | null = null;
  private windGain: GainNode | null = null;
  private windFilter: BiquadFilterNode | null = null;
  private roadGain: GainNode | null = null;
  private roadFilter: BiquadFilterNode | null = null;
  private seaGain: GainNode | null = null;
  private lopeDepth: GainNode | null = null;

  private spec: CarSpec = getCarSpec();
  private started = false;
  private lastGear = 1;
  private lastPop = 0;
  private lastBang = 0;
  private bangCooldown = 0;
  private peakThrottle = 0;
  private liftCooldown = 0;
  private crackleTimer = 0;
  private spool = 0;
  private limiterPhase = 0;
  private revTimer = 0;
  private birdTimer = 6;
  muted = false;
  volume = 0.95;
  private surfaceSound: SurfaceSoundParams | null = null;

  /** Surface grammar hook. Values are copied, so the caller may reuse
   *  one params object and mutate sprayIntensity per frame. */
  setSurfaceSound(params: SurfaceSoundParams | null): void {
    if (!params) {
      this.surfaceSound = null;
      return;
    }
    if (!this.surfaceSound) {
      this.surfaceSound = { squeal: 1, scrub: 1, rumble: 1, scrubHz: 0, patter: 0 };
    }
    this.surfaceSound.squeal = clamp(params.squeal, 0, 1.4);
    this.surfaceSound.scrub = clamp(params.scrub, 0, 2.5);
    this.surfaceSound.rumble = clamp(params.rumble, 0, 5);
    this.surfaceSound.scrubHz = clamp(params.scrubHz, 0, 2400);
    this.surfaceSound.patter = clamp(params.patter, 0, 1);
    this.surfaceSound.sprayIntensity = clamp(params.sprayIntensity ?? 0, 0, 1);
  }

  setCar(spec: CarSpec): void {
    this.spec = spec;
    this.profile = engineProfileForSpec(spec);
    this.lastGear = 1;
    this.spool = 0;
    this.peakThrottle = 0;
    this.freeRevActive = false;
    this.freeRevRpm = spec.idleRpm;
    this.nitroLatch = null;
    this.wasNitro = false;
  }

  /** Dual tone horn, hold to honk. Idempotent and safe before start
   *  or while muted: the held state is remembered and sounds as soon
   *  as the graph exists and the master is open. Coordinator binds
   *  KeyH keydown (ignore repeat) to hornStart, keyup and window
   *  blur to hornStop. */
  hornStart(): void {
    if (this.hornHeld) return;
    this.hornHeld = true;
    if (!this.context || !this.master || this.hornNodes) return;
    const ctx = this.context;
    const now = ctx.currentTime;
    const filter = ctx.createBiquadFilter();
    filter.type = "lowpass";
    filter.frequency.value = 1900;
    filter.Q.value = 1.4;
    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(0.16, now + 0.012);
    filter.connect(gain).connect(this.master);
    const cleanup: AudioNode[] = [filter, gain];
    // Small send into the generated space for the valley tail.
    if (this.spaceSend) {
      const send = ctx.createGain();
      send.gain.value = 0.18;
      gain.connect(send).connect(this.spaceSend);
      cleanup.push(send);
    }
    const oscLow = ctx.createOscillator();
    oscLow.type = "sawtooth";
    oscLow.frequency.value = HORN_FREQUENCIES[0];
    const lowGain = ctx.createGain();
    lowGain.gain.value = 0.62;
    oscLow.connect(lowGain).connect(filter);
    cleanup.push(lowGain);
    const oscHigh = ctx.createOscillator();
    oscHigh.type = "square";
    oscHigh.frequency.value = HORN_FREQUENCIES[1];
    const highGain = ctx.createGain();
    highGain.gain.value = 0.34;
    oscHigh.connect(highGain).connect(filter);
    cleanup.push(highGain);
    oscLow.start(now);
    oscHigh.start(now);
    this.hornNodes = { oscLow, oscHigh, gain, cleanup };
  }

  hornStop(): void {
    this.hornHeld = false;
    if (!this.context || !this.hornNodes) return;
    const now = this.context.currentTime;
    const nodes = this.hornNodes;
    this.hornNodes = null;
    nodes.gain.gain.cancelScheduledValues(now);
    nodes.gain.gain.setTargetAtTime(0.0001, now, 0.02);
    nodes.oscLow.stop(now + 0.12);
    nodes.oscHigh.stop(now + 0.12);
    // Disconnect the whole chain once the oscillators end, or
    // every honk leaves a silent filter and gain wired to master.
    nodes.oscLow.onended = () => {
      for (const node of nodes.cleanup) node.disconnect();
      nodes.oscLow.disconnect();
      nodes.oscHigh.disconnect();
    };
  }

  /** Free revving in neutral or parked. Coordinator binds KeyG (or
   *  neutral plus throttle) down to freeRev(true) and up to
   *  freeRev(false). While active, update drives the engine voice
   *  from an internal RPM with inertia, bouncing off the hard cut
   *  limiter with stutter and pops, and firing crackle on release.
   *  Optional throttle 0 to 1 shapes how high it climbs. */
  freeRev(active: boolean, throttle = 1): void {
    if (active && !this.freeRevActive) {
      this.freeRevRpm = Math.max(this.freeRevRpm, this.spec.idleRpm);
      this.freeRevLimiterPops = 0;
    }
    if (!active && this.freeRevActive && this.context && !this.muted) {
      // Lift off pops after a hard rev, density follows the tune.
      if (this.freeRevRpm > this.spec.redline * 0.55) {
        this.afterfireSeries(
          2 + Math.round(this.spec.exhaustCrackle * 3), 0.55, 0.4);
        if (this.spec.turbo && this.spool > 0.3) {
          this.blowOff(clamp(this.spool, 0, 1));
        }
      }
    }
    this.freeRevActive = active;
    this.freeRevThrottle = clamp(throttle, 0, 1);
  }

  get isFreeRevving(): boolean {
    return this.freeRevActive;
  }

  /** Nitro sound latch. Optional: update already reads
   *  state.nitroActive and boostLevel, so the coordinator only needs
   *  this when driving the sound from input instead of sim state.
   *  Pass null to hand control back to the sim state. */
  setNitroSound(active: boolean | null, level = 1): void {
    this.nitroLatch = active;
    this.nitroLevel = clamp(level, 0, 1);
  }

  /** Public turbo release for coordinator events. Flutter cars chirp,
   *  BOV cars hiss, decided by the car profile. */
  turboRelease(strength = 0.8): void {
    this.blowOff(clamp(strength, 0, 1));
  }

  async start(): Promise<void> {
    if (!this.context) {
      const AudioCtor =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new AudioCtor();
      this.context = ctx;

      // Master chain: volume and mute, gentle glue, then a fast limiter
      // so stacked layers and afterfire can never clip the output.
      this.master = ctx.createGain();
      this.master.gain.value = this.muted ? 0 : this.volume;
      const glue = ctx.createDynamicsCompressor();
      glue.threshold.value = -6;
      glue.knee.value = 10;
      glue.ratio.value = 2;
      glue.attack.value = 0.01;
      glue.release.value = 0.2;
      const limiter = ctx.createDynamicsCompressor();
      // A DynamicsCompressor is not a true peak limiter, its attack
      // smoothing lets transients overshoot. Threshold sits at minus
      // 5 dB so the worst stack, full load plus drift tire plus wind
      // plus a collision burst, still lands below 0 dBFS, and the
      // release is slow enough not to pump between afterfire pops.
      limiter.threshold.value = -5;
      limiter.knee.value = 0;
      limiter.ratio.value = 20;
      limiter.attack.value = 0.0008;
      limiter.release.value = 0.12;
      this.master.connect(glue).connect(limiter).connect(ctx.destination);
      // Volume buses. Engine carries the harmonic stack, intake and
      // turbo. Exhaust carries afterfire bangs only, so the player
      // can turn the explosions up without the engine following.
      // Tire carries squeal and scrub. Ambience carries wind, road,
      // sea and birds. All feed the master limiter chain.
      const makeBus = (level: number) => {
        const bus = ctx.createGain();
        bus.gain.value = level;
        bus.connect(this.master as GainNode);
        return bus;
      };
      this.engineBus = makeBus(this.volumes.engine);
      this.exhaustBus = makeBus(this.volumes.exhaust);
      this.tireBus = makeBus(this.volumes.tire);
      this.ambienceBus = makeBus(this.volumes.ambience);

      // Generated coastal space: short stereo impulse, no recorded audio.
      const impulseLength = Math.floor(ctx.sampleRate * 1.65);
      const impulse = ctx.createBuffer(2, impulseLength, ctx.sampleRate);
      for (let channel = 0; channel < 2; channel++) {
        const data = impulse.getChannelData(channel);
        let smooth = 0;
        for (let i = 0; i < impulseLength; i++) {
          const decay = Math.pow(1 - i / impulseLength, 2.7);
          smooth = smooth * 0.72 + (Math.random() * 2 - 1) * 0.28;
          data[i] = smooth * decay * 0.55;
        }
      }
      const convolver = ctx.createConvolver();
      convolver.buffer = impulse;
      const spaceReturn = ctx.createGain();
      spaceReturn.gain.value = 0.1;
      this.spaceSend = ctx.createGain();
      this.spaceSend.gain.value = 0.5;
      this.spaceSend.connect(convolver).connect(spaceReturn).connect(this.master);

      // Touge slapback: short sparse impulse, discrete early taps at
      // about 90, 170, and 260 ms so a loud bang echoes off guardrails
      // and retaining walls instead of washing into the coastal space.
      // Return rides the exhaust bus, so the exhaust slider owns it.
      const slapLength = Math.floor(ctx.sampleRate * 0.32);
      const slapImpulse = ctx.createBuffer(2, slapLength, ctx.sampleRate);
      for (let channel = 0; channel < 2; channel++) {
        const data = slapImpulse.getChannelData(channel);
        const taps: Array<[number, number]> = channel === 0
          ? [[0.09, 0.5], [0.17, 0.32], [0.26, 0.18]]
          : [[0.105, 0.44], [0.19, 0.27], [0.285, 0.14]];
        for (const [delay, level] of taps) {
          const start = Math.floor(delay * ctx.sampleRate);
          let smooth = 0;
          for (let i = 0; i < 900 && start + i < slapLength; i++) {
            smooth = smooth * 0.55 + (Math.random() * 2 - 1) * 0.45;
            data[start + i] += smooth * level * Math.exp(-i / 260);
          }
        }
      }
      const slapConvolver = ctx.createConvolver();
      slapConvolver.buffer = slapImpulse;
      const slapReturn = ctx.createGain();
      slapReturn.gain.value = 0.85;
      this.slapSend = ctx.createGain();
      this.slapSend.gain.value = 0.9;
      this.slapSend.connect(slapConvolver).connect(slapReturn)
        .connect(this.exhaustBus as GainNode);

      // Two generated noise colors. White feeds shaped layers that bring
      // their own filters, soft feeds wind, road, and sea.
      const makeNoise = (softness: number, scale: number) => {
        const buffer = ctx.createBuffer(1, ctx.sampleRate * 2, ctx.sampleRate);
        const data = buffer.getChannelData(0);
        let last = 0;
        for (let i = 0; i < data.length; i++) {
          const white = Math.random() * 2 - 1;
          last = last * softness + white * (1 - softness);
          data[i] = last * scale;
        }
        return buffer;
      };
      this.whiteBuffer = makeNoise(0, 0.7);
      this.softBuffer = makeNoise(0.72, 1.9);
      const loopNoise = (buffer: AudioBuffer, rate: number) => {
        const src = ctx.createBufferSource();
        src.buffer = buffer;
        src.loop = true;
        src.playbackRate.value = rate;
        src.start(0, Math.random() * 1.4);
        return src;
      };

      // Engine bus, back to front: level, shift cut, rev limiter stutter.
      this.limiterGain = ctx.createGain();
      this.limiterGain.connect(this.engineBus as GainNode);
      this.limiterGain.connect(this.spaceSend);
      this.shiftGain = ctx.createGain();
      this.shiftGain.connect(this.limiterGain);
      this.engineGain = ctx.createGain();
      this.engineGain.gain.value = 0.0001;
      this.engineGain.connect(this.shiftGain);

      // Firing pulse modulation. A triangle at the firing rate chops the
      // exhaust so individual pulses read at idle and merge into a scream
      // as depth falls with rpm.
      this.pulseGain = ctx.createGain();
      this.pulseGain.gain.value = 0.82;
      this.pulseGain.connect(this.engineGain);
      this.pulseOsc = ctx.createOscillator();
      this.pulseOsc.type = "triangle";
      this.pulseDepth = ctx.createGain();
      this.pulseDepth.gain.value = 0.18;
      this.pulseOsc.connect(this.pulseDepth).connect(this.pulseGain.gain);
      this.pulseOsc.start();

      // Exhaust formant and brightness filter, then a saturating shaper
      // whose drive follows load. Throttle opens the whole stack, it
      // does not just get louder.
      this.exhaustPeak = ctx.createBiquadFilter();
      this.exhaustPeak.type = "peaking";
      this.exhaustPeak.frequency.value = 800;
      this.exhaustPeak.Q.value = 1.1;
      this.exhaustPeak.gain.value = 3;
      this.exhaustPeak.connect(this.pulseGain);
      this.exhaustFilter = ctx.createBiquadFilter();
      this.exhaustFilter.type = "lowpass";
      this.exhaustFilter.frequency.value = 900;
      this.exhaustFilter.Q.value = 0.9;
      this.exhaustFilter.connect(this.exhaustPeak);
      const shaper = ctx.createWaveShaper();
      const curve = new Float32Array(512);
      for (let i = 0; i < curve.length; i++) {
        const x = (i / (curve.length - 1)) * 2 - 1;
        curve[i] = Math.tanh(1.25 * x) / Math.tanh(1.25);
      }
      shaper.curve = curve;
      shaper.oversample = "2x";
      const shaperTrim = ctx.createGain();
      shaperTrim.gain.value = 0.7;
      shaper.connect(shaperTrim).connect(this.exhaustFilter);
      this.driveGain = ctx.createGain();
      this.driveGain.gain.value = 0.8;
      this.driveGain.connect(shaper);

      // Harmonic orders. Slight fixed detune per order keeps the stack
      // from sounding like one organ stop, and a slow lope wobbles the
      // firing order at idle only.
      const orders: Array<{ order: number; type: OscillatorType; detune: number }> = [
        { order: 0.5, type: "sine", detune: 0 },
        { order: 1, type: "sawtooth", detune: 0 },
        { order: 1.5, type: "square", detune: 4 },
        { order: 2, type: "sawtooth", detune: -3 },
        { order: 3, type: "triangle", detune: 5 },
        { order: 4, type: "sawtooth", detune: -6 },
        { order: 6, type: "sine", detune: 8 }
      ];
      const lope = ctx.createOscillator();
      lope.type = "sine";
      lope.frequency.value = 6.3;
      const lopeDepth = ctx.createGain();
      lopeDepth.gain.value = 14;
      this.lopeDepth = lopeDepth;
      lope.connect(lopeDepth);
      lope.start();
      this.harmonics = orders.map(({ order, type, detune }) => {
        const osc = ctx.createOscillator();
        osc.type = type;
        osc.detune.value = detune;
        const gain = ctx.createGain();
        gain.gain.value = 0.0001;
        osc.connect(gain).connect(this.driveGain as GainNode);
        osc.start();
        if (order === 1 || order === 2) lopeDepth.connect(osc.detune);
        return { osc, gain, order };
      });

      // Exhaust breath: shaped noise riding the firing rate, the air
      // between pulses. It runs through the shift cut with the engine.
      this.exhaustNoiseFilter = ctx.createBiquadFilter();
      this.exhaustNoiseFilter.type = "bandpass";
      this.exhaustNoiseFilter.frequency.value = 500;
      this.exhaustNoiseFilter.Q.value = 0.65;
      this.exhaustNoiseGain = ctx.createGain();
      this.exhaustNoiseGain.gain.value = 0.0001;
      loopNoise(this.whiteBuffer, 0.94)
        .connect(this.exhaustNoiseFilter)
        .connect(this.exhaustNoiseGain)
        .connect(this.engineGain);

      // Intake roar, separate from exhaust: opens with throttle and rpm,
      // vanishes on lift, which is half of how load reads.
      this.intakeFilter = ctx.createBiquadFilter();
      this.intakeFilter.type = "bandpass";
      this.intakeFilter.frequency.value = 620;
      this.intakeFilter.Q.value = 0.7;
      this.intakeGain = ctx.createGain();
      this.intakeGain.gain.value = 0.0001;
      loopNoise(this.whiteBuffer, 0.81)
        .connect(this.intakeFilter)
        .connect(this.intakeGain)
        .connect(this.engineBus as GainNode);
      this.intakeGain.connect(this.spaceSend);

      // Turbo whistle driven by the spool state in update.
      this.turboOsc = ctx.createOscillator();
      this.turboOsc.type = "sine";
      this.turboOsc.frequency.value = 2200;
      this.turboGain = ctx.createGain();
      this.turboGain.gain.value = 0.0001;
      this.turboOsc.connect(this.turboGain).connect(this.engineBus as GainNode);
      this.turboOsc.start();
      // Second detuned whistle for twin turbo character. Profile
      // decides how much of it speaks per car.
      this.turboOsc2 = ctx.createOscillator();
      this.turboOsc2.type = "sine";
      this.turboOsc2.frequency.value = 2600;
      this.turboGain2 = ctx.createGain();
      this.turboGain2.gain.value = 0.0001;
      this.turboOsc2.connect(this.turboGain2).connect(this.engineBus as GainNode);
      this.turboOsc2.start();

      // Nitro layer: swept resonant bandpass noise plus a muffled
      // turbine hum, gain driven in update. Ignition punch is an
      // event thump on the rising edge.
      this.nitroNoiseFilter = ctx.createBiquadFilter();
      this.nitroNoiseFilter.type = "bandpass";
      this.nitroNoiseFilter.frequency.value = 900;
      this.nitroNoiseFilter.Q.value = 1.6;
      this.nitroNoiseGain = ctx.createGain();
      this.nitroNoiseGain.gain.value = 0.0001;
      loopNoise(this.whiteBuffer, 1.13)
        .connect(this.nitroNoiseFilter)
        .connect(this.nitroNoiseGain)
        .connect(this.engineBus as GainNode);
      this.nitroHumOsc = ctx.createOscillator();
      this.nitroHumOsc.type = "triangle";
      this.nitroHumOsc.frequency.value = 180;
      this.nitroHumGain = ctx.createGain();
      this.nitroHumGain.gain.value = 0.0001;
      this.nitroHumOsc.connect(this.nitroHumGain).connect(this.engineBus as GainNode);
      this.nitroHumOsc.start();

      // Tire: a narrow squeal band that tracks slip plus a broadband
      // scrub band for wheelspin and loose surfaces, panned by slip.
      this.tirePan = ctx.createStereoPanner();
      this.tirePan.connect(this.tireBus as GainNode);
      this.tirePan.connect(this.spaceSend);
      this.tireSquealFilter = ctx.createBiquadFilter();
      this.tireSquealFilter.type = "bandpass";
      this.tireSquealFilter.frequency.value = 950;
      this.tireSquealFilter.Q.value = 6.5;
      this.tireSquealGain = ctx.createGain();
      this.tireSquealGain.gain.value = 0.0001;
      loopNoise(this.whiteBuffer, 1.07)
        .connect(this.tireSquealFilter)
        .connect(this.tireSquealGain)
        .connect(this.tirePan);
      this.tireScrubFilter = ctx.createBiquadFilter();
      this.tireScrubFilter.type = "bandpass";
      this.tireScrubFilter.frequency.value = 520;
      this.tireScrubFilter.Q.value = 0.75;
      this.tireScrubGain = ctx.createGain();
      this.tireScrubGain.gain.value = 0.0001;
      loopNoise(this.whiteBuffer, 0.67)
        .connect(this.tireScrubFilter)
        .connect(this.tireScrubGain)
        .connect(this.tirePan);

      // Wind rush, two decorrelated soft noise feeds panned apart.
      this.windFilter = ctx.createBiquadFilter();
      this.windFilter.type = "lowpass";
      this.windFilter.frequency.value = 420;
      this.windGain = ctx.createGain();
      this.windGain.gain.value = 0.0001;
      this.windFilter.connect(this.windGain).connect(this.ambienceBus as GainNode);
      for (const panValue of [-0.55, 0.55]) {
        const pan = ctx.createStereoPanner();
        pan.pan.value = panValue;
        pan.connect(this.windFilter);
        loopNoise(this.softBuffer, panValue < 0 ? 0.51 : 0.59).connect(pan);
      }

      // Road rumble and surface coarseness.
      this.roadFilter = ctx.createBiquadFilter();
      this.roadFilter.type = "lowpass";
      this.roadFilter.frequency.value = 160;
      this.roadGain = ctx.createGain();
      this.roadGain.gain.value = 0.0001;
      loopNoise(this.softBuffer, 0.33)
        .connect(this.roadFilter)
        .connect(this.roadGain)
        .connect(this.ambienceBus as GainNode);

      // Brake hiss: hot discs and pads venting through the arch.
      // Narrow high band, gain driven by brake heat in update.
      const hissFilter = ctx.createBiquadFilter();
      hissFilter.type = "bandpass";
      hissFilter.frequency.value = 5200;
      hissFilter.Q.value = 0.8;
      this.brakeHissGain = ctx.createGain();
      this.brakeHissGain.gain.value = 0.0001;
      loopNoise(this.whiteBuffer, 1.31)
        .connect(hissFilter)
        .connect(this.brakeHissGain)
        .connect(this.tireBus as GainNode);

      // Sea and coastal wind ambience with a slow swell.
      const seaFilter = ctx.createBiquadFilter();
      seaFilter.type = "bandpass";
      seaFilter.frequency.value = 420;
      seaFilter.Q.value = 0.45;
      this.seaGain = ctx.createGain();
      this.seaGain.gain.value = 0.011;
      loopNoise(this.softBuffer, 0.21)
        .connect(seaFilter)
        .connect(this.seaGain)
        .connect(this.ambienceBus as GainNode);
      this.seaGain.connect(this.spaceSend);
      const swell = ctx.createOscillator();
      swell.frequency.value = 0.07;
      const swellGain = ctx.createGain();
      swellGain.gain.value = 0.005;
      swell.connect(swellGain).connect(this.seaGain.gain);
      swell.start();
    }
    if (this.context.state === "suspended") await this.context.resume();
    if (!this.started) {
      this.started = true;
      this.crank();
    }
    if (this.hornHeld && !this.hornNodes) {
      this.hornHeld = false;
      this.hornStart();
    }
  }

  setMuted(muted: boolean): void {
    this.muted = muted;
    if (this.context && this.master) {
      this.master.gain.setTargetAtTime(
        muted ? 0 : this.volume,
        this.context.currentTime,
        0.04
      );
    }
  }

  setVolume(volume: number): void {
    this.setVolumes({ master: volume });
  }

  setVolumes(partial: Partial<AudioVolumes>): void {
    for (const key of ["master", "engine", "exhaust", "tire", "ambience"] as const) {
      const value = partial[key];
      if (typeof value === "number" && Number.isFinite(value)) {
        this.volumes[key] = clamp(value, 0, 1.5);
      }
    }
    this.volume = this.volumes.master;
    if (!this.context) return;
    const now = this.context.currentTime;
    if (this.master) {
      this.master.gain.setTargetAtTime(
        this.muted ? 0 : this.volumes.master, now, 0.04);
    }
    const buses: Array<[GainNode | null, number]> = [
      [this.engineBus, this.volumes.engine],
      [this.exhaustBus, this.volumes.exhaust],
      [this.tireBus, this.volumes.tire],
      [this.ambienceBus, this.volumes.ambience]
    ];
    for (const [bus, level] of buses) {
      if (bus) bus.gain.setTargetAtTime(level, now, 0.04);
    }
  }

  // One shaped noise burst, optionally scheduled ahead on the audio clock.
  private burstAt(
    when: number,
    duration: number,
    filterFreq: number,
    gainValue: number,
    type: BiquadFilterType = "lowpass",
    q = 0.8,
    destination?: GainNode | null,
    slap = false
  ): void {
    if (!this.context || !this.master || !this.whiteBuffer || this.muted) return;
    const ctx = this.context;
    const src = ctx.createBufferSource();
    src.buffer = this.whiteBuffer;
    src.playbackRate.value = 0.75 + Math.random() * 0.6;
    const filter = ctx.createBiquadFilter();
    filter.type = type;
    filter.frequency.value = filterFreq;
    filter.Q.value = q;
    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, when);
    gain.gain.exponentialRampToValueAtTime(Math.max(0.0002, gainValue), when + 0.006);
    gain.gain.exponentialRampToValueAtTime(0.0001, when + duration);
    src.connect(filter).connect(gain).connect(destination ?? this.master);
    if (this.spaceSend) gain.connect(this.spaceSend);
    if (slap && this.slapSend) gain.connect(this.slapSend);
    src.start(when, Math.random() * 1.4);
    src.stop(when + duration + 0.03);
  }

  private burst(
    duration: number,
    filterFreq: number,
    gainValue: number,
    type: BiquadFilterType = "lowpass",
    q = 0.8
  ): void {
    if (!this.context) return;
    this.burstAt(this.context.currentTime, duration, filterFreq, gainValue, type, q);
  }

  // Low sine thump under pops, clunks, and impacts so they land in the
  // chest and not only in the tweeters.
  private thumpAt(when: number, fromHz: number, gainValue: number, duration = 0.16, destination?: GainNode | null): void {
    if (!this.context || !this.master || this.muted) return;
    const ctx = this.context;
    const osc = ctx.createOscillator();
    osc.type = "sine";
    osc.frequency.setValueAtTime(fromHz, when);
    osc.frequency.exponentialRampToValueAtTime(Math.max(32, fromHz * 0.48), when + duration);
    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, when);
    gain.gain.exponentialRampToValueAtTime(gainValue, when + 0.008);
    gain.gain.exponentialRampToValueAtTime(0.0001, when + duration);
    osc.connect(gain).connect(destination ?? this.master);
    osc.start(when);
    osc.stop(when + duration + 0.03);
  }

  // Starter churn then catch, once, when audio first starts.
  private crank(): void {
    if (!this.context || this.muted) return;
    const now = this.context.currentTime;
    for (let i = 0; i < 5; i++) {
      this.burstAt(now + i * 0.085, 0.07, 380, 0.05, "bandpass", 1.4);
      this.thumpAt(now + i * 0.085, 72, 0.045, 0.08);
    }
    this.burstAt(now + 0.45, 0.16, 900, 0.07, "bandpass", 0.7);
    this.thumpAt(now + 0.45, 120, 0.11, 0.22);
  }

  collision(intensity: number): void {
    const amount = clamp(intensity, 0, 1);
    if (amount < 0.04 || !this.context) return;
    const now = this.context.currentTime;
    this.burst(0.2 + amount * 0.22, 300 + amount * 520, 0.1 + amount * 0.2);
    this.burst(0.08, 2600, 0.04 + amount * 0.08, "highpass");
    this.thumpAt(now, 95, 0.08 + amount * 0.15, 0.24);
  }

  // One afterfire pop: crack on top, thump underneath, random pitch so
  // a series never sounds like the same sample retriggered.
  private afterfireAt(when: number, strength: number): void {
    const s = clamp(strength, 0, 1.45);
    // Character per car: cylinder count drops the thump, the tune
    // scales the crack. V10 hits deepest, Alpen cracks sharpest,
    // Sakura and Kaze pop through turbos with a breathier top.
    const tune = this.spec.exhaustBang;
    const thumpHz = clamp(150 - this.spec.cylinders * 5.2, 78, 128);
    const bus = this.exhaustBus;
    // Explosion stack, louder than the old pop by design: a hard
    // crack transient, a chest thump, a sub drop under it, and a
    // breathy tail. The master limiter threshold holds the stack
    // below clipping; the exhaust volume slider owns the level.
    const slap = slapbackSendLevel(s) > 0;
    this.burstAt(when, 0.07 + Math.random() * 0.05,
      620 + Math.random() * 820 * (this.spec.turbo ? 0.9 : 1.12),
      0.46 * s * tune, "bandpass", 0.9, bus, slap);
    this.burstAt(when, 0.035, 2300 + Math.random() * 1700,
      0.19 * s * tune, "highpass", 0.8, bus);
    this.burstAt(when, 0.16 + Math.random() * 0.08,
      240 + Math.random() * 160, 0.20 * s * tune, "lowpass", 0.7, bus, slap);
    this.thumpAt(when, thumpHz + Math.random() * 38, 0.36 * s * tune, 0.18, bus);
    this.thumpAt(when, 58 + Math.random() * 14, 0.22 * s * tune, 0.26, bus);
    if (s > 0.72) {
      // Big bang gets a short echo tail off the roadside.
      this.burstAt(when + 0.09 + Math.random() * 0.05, 0.09,
        480 + Math.random() * 420, 0.12 * s, "bandpass", 0.7, bus);
      this.thumpAt(when + 0.11, thumpHz * 0.8, 0.10 * s * tune, 0.16, bus);
    }
  }

  private afterfireSeries(count: number, strength: number, spread: number): void {
    if (!this.context) return;
    const now = this.context.currentTime;
    let when = now + 0.02;
    for (let i = 0; i < count; i++) {
      const fade = 1 - (i / Math.max(1, count)) * 0.55;
      this.afterfireAt(when, strength * fade * (0.65 + Math.random() * 0.6));
      when += (spread / count) * (0.45 + Math.random() * 1.1);
    }
  }

  // Turbo release on lift, character per car profile. Flutter cars
  // get the compressor surge chirp train, stutututu, five to seven
  // descending pulses at 14 to 18 Hz. BOV cars get one smooth
  // pressurised hiss with a high pass sweep, psssh.
  private blowOff(strength: number): void {
    if (!this.context || !this.spec.turbo) return;
    const now = this.context.currentTime;
    const profile = this.profile;
    if (profile.flutter) {
      const plan = flutterPlan(strength);
      for (let i = 0; i < plan.chirps; i++) {
        const when = now + i * plan.spacing * (0.92 + Math.random() * 0.16);
        const hz = plan.startHz +
          (plan.endHz - plan.startHz) * (i / Math.max(1, plan.chirps - 1));
        this.burstAt(when, 0.045, hz,
          0.1 * strength * (1 - i * 0.11), "bandpass", 2.8,
          this.engineBus);
      }
    } else {
      this.burstAt(now, 0.34, 5200, 0.11 * strength, "highpass", 0.7,
        this.engineBus);
      this.burstAt(now + 0.02, 0.26, 3400, 0.07 * strength, "bandpass", 1.4,
        this.engineBus);
      this.burstAt(now + 0.1, 0.18, 2100, 0.04 * strength, "bandpass", 1.8,
        this.engineBus);
    }
  }

  private shiftClunk(strength: number): void {
    if (!this.context) return;
    const now = this.context.currentTime;
    this.burstAt(now, 0.045, 1500, 0.07 * strength, "bandpass", 1.8);
    this.thumpAt(now, 82, 0.1 * strength, 0.1);
  }

  private birdChirp(): void {
    if (!this.context || !this.master || this.muted) return;
    const ctx = this.context;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    const now = ctx.currentTime;
    const base = 2600 + Math.random() * 1400;
    osc.type = "sine";
    osc.frequency.setValueAtTime(base, now);
    osc.frequency.exponentialRampToValueAtTime(base * 1.35, now + 0.07);
    osc.frequency.exponentialRampToValueAtTime(base * 0.9, now + 0.16);
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(0.016, now + 0.03);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.2);
    osc.connect(gain).connect(this.master);
    osc.start(now);
    osc.stop(now + 0.22);
  }

  update(state: CarState, throttle: number, running: boolean, dt = 1 / 60): void {
    if (
      !this.context || !this.engineGain || !this.exhaustFilter || !this.exhaustPeak ||
      !this.driveGain || !this.pulseOsc || !this.pulseDepth || !this.pulseGain ||
      !this.shiftGain || !this.limiterGain || !this.turboOsc || !this.turboGain ||
      !this.intakeGain || !this.intakeFilter || !this.exhaustNoiseGain ||
      !this.exhaustNoiseFilter || !this.tireSquealGain || !this.tireSquealFilter ||
      !this.tireScrubGain || !this.tireScrubFilter || !this.tirePan ||
      !this.windGain || !this.windFilter || !this.roadGain || !this.roadFilter
    ) return;
    const ctx = this.context;
    const now = ctx.currentTime;
    const spec = this.spec;
    const step = clamp(dt, 0.001, 0.1);

    // Menu rev blip borrows the same voice: update keeps being called
    // with running false, so the blip shapes rpm and throttle here.
    let menuRev = 0;
    if (this.revTimer > 0) {
      this.revTimer = Math.max(0, this.revTimer - step);
      const progress = 1 - this.revTimer / 0.95;
      menuRev = Math.pow(Math.sin(Math.PI * clamp(progress, 0, 1)), 1.15);
    }
    // Free rev overrides the voice with internal RPM inertia, parked
    // or rolling. Limiter hits inside freeRevStep bounce the needle
    // and queue stutter pops below.
    const speed = running ? Math.hypot(state.forwardSpeed, state.sideSpeed) : 0;
    const revActive = freeRevAudible(this.freeRevActive, running, speed);
    let freeRevLimiterHit = false;
    if (revActive) {
      const [nextRpm, hit] = freeRevStep(
        this.freeRevRpm, this.freeRevThrottle,
        spec.idleRpm, spec.redline, step);
      this.freeRevRpm = nextRpm;
      freeRevLimiterHit = hit;
      if (hit) this.freeRevLimiterPops++;
    }
    const audible = running || menuRev > 0.03 || revActive;
    const effThrottle = revActive
      ? this.freeRevThrottle
      : running ? clamp(throttle, 0, 1) : menuRev;
    const effRpm = revActive
      ? this.freeRevRpm
      : running
        ? Math.max(spec.idleRpm * 0.8, state.rpm)
        : spec.idleRpm + menuRev * (spec.redline * 0.64 - spec.idleRpm);
    const rpmNorm = clamp((effRpm - spec.idleRpm) / (spec.redline - spec.idleRpm), 0, 1);
    const firingHz = Math.max(22, (effRpm / 60) * (spec.cylinders / 2) * spec.audioPitch);
    const rough = spec.audioRoughness;

    // Load is throttle through a torque hump, so full throttle at low
    // rpm growls and full throttle at high rpm screams, while a closed
    // throttle at high rpm is overrun, not quiet cruise.
    const torqueShape = 0.45 + 0.55 * Math.sin(Math.PI * clamp(0.12 + 0.76 * rpmNorm, 0, 1));
    // Running, effThrottle is sim engineLoad: pedal already weighted
    // by the torque band, dipped by the shift envelope, and lifted by
    // nitro, so it is the load. Shaping it again here double dipped
    // every shift to about minus 18 dB and stacked nitro twice. Only
    // the menu rev, which has no sim load behind it, gets shaped.
    const load = !audible
      ? 0
      : running && !revActive
        ? clamp(effThrottle, 0, 1)
        : effThrottle * (0.5 + 0.5 * torqueShape);
    const overrun =
      running && effThrottle < 0.14 && rpmNorm > 0.3 && speed > 7
        ? clamp((rpmNorm - 0.3) / 0.7, 0, 1) * clamp(speed / 26, 0, 1)
        : 0;

    // Harmonic stack. Sub and half order carry idle and overrun burble,
    // upper orders arrive with load and rpm. This crossfade is the
    // timbre change the old fixed gain stack could not make.
    const r = rpmNorm;
    // Three layers per car profile: low combustion pulse (orders 0.5
    // and 1, firing frequency), mid intake roar (1.5 and 2 through
    // the load tracked bandpass stack), high exhaust scream (3, 4, 6
    // detuned, scaled by rpmNorm to the profile scream exponent).
    const profile = this.profile;
    if (this.lopeDepth) {
      this.lopeDepth.gain.setTargetAtTime(14 * (1 - r) * (1 - load * 0.55), now, 0.1);
    }
    for (const voice of this.harmonics) {
      voice.osc.frequency.setTargetAtTime(firingHz * voice.order, now, 0.022);
      voice.gain.gain.setTargetAtTime(
        audible
          ? engineOrderGain(profile, voice.order, r, load, overrun, rough)
          : 0.0001,
        now, 0.045);
    }
    this.pulseOsc.frequency.setTargetAtTime(firingHz, now, 0.022);
    const pulseDepth = clamp(0.44 - r * 0.27 + overrun * 0.16, 0.09, 0.52) * (0.72 + 0.28 * rough);
    this.pulseGain.gain.setTargetAtTime(1 - pulseDepth * 0.5, now, 0.05);
    this.pulseDepth.gain.setTargetAtTime(pulseDepth * 0.5, now, 0.05);

    this.driveGain.gain.setTargetAtTime(0.75 + load * 0.8 + overrun * 0.25, now, 0.05);
    const brightness = clamp(430 + r * 2000 + load * 2800 + rough * 450, 380, 7400);
    this.exhaustFilter.frequency.setTargetAtTime(brightness, now, 0.045);
    this.exhaustFilter.Q.setTargetAtTime(0.75 + load * 0.85 + rough * 0.35, now, 0.07);
    this.exhaustPeak.frequency.setTargetAtTime(620 + load * 950 + r * 750, now, 0.06);
    this.exhaustPeak.gain.setTargetAtTime(1.1 + load * 3 + overrun * 1.6, now, 0.06);

    const engineLevel = audible
      ? 0.2 + load * 0.16 + r * 0.035 + overrun * 0.07 + (state.nitroActive && running ? 0.01 : 0)
      : 0.0001;
    this.engineGain.gain.setTargetAtTime(engineLevel, now, 0.05);

    // Exhaust breath between pulses, intake roar on top of load.
    this.exhaustNoiseFilter.frequency.setTargetAtTime(
      clamp(firingHz * (3.2 + load * 2.4), 260, 3400), now, 0.05
    );
    this.exhaustNoiseGain.gain.setTargetAtTime(
      audible ? 0.02 + load * (0.03 + r * 0.055) + overrun * 0.05 : 0.0001, now, 0.06
    );
    this.intakeFilter.frequency.setTargetAtTime(430 + effRpm * 0.17 + load * 640, now, 0.06);
    this.intakeGain.gain.setTargetAtTime(
      audible
        ? Math.pow(effThrottle, 1.25) * (0.035 + r * 0.2) * profile.intake
        : 0.0001, now, 0.055
    );

    // Turbo spool has inertia. It lags throttle on the way up, which is
    // what makes a launch build, and dumps on lift as flutter.
    const spoolTarget = spec.turbo && audible ? load * clamp(r / 0.62, 0, 1) : 0;
    const spoolRate = spoolTarget > this.spool ? 2.1 : 3.6;
    this.spool += (spoolTarget - this.spool) * (1 - Math.exp(-step * spoolRate));
    this.turboOsc.frequency.setTargetAtTime(1500 + this.spool * 3400 + r * 450, now, 0.07);
    this.turboGain.gain.setTargetAtTime(
      spec.turbo
        ? 0.0001 + Math.pow(this.spool, 1.5) * 0.038 * profile.turboWhistle
        : 0.0001, now, 0.07
    );
    if (this.turboOsc2 && this.turboGain2) {
      this.turboOsc2.frequency.setTargetAtTime(
        1750 + this.spool * 3650 + r * 520, now, 0.07);
      this.turboGain2.gain.setTargetAtTime(
        spec.turbo
          ? 0.0001 + Math.pow(this.spool, 1.7) * 0.02 * profile.turboWhistle
          : 0.0001, now, 0.07
      );
    }

    // Nitro sound: swept bandpass whoosh plus turbine hum while
    // active, sub punch on the ignition edge. Sim state drives it by
    // default, setNitroSound latch overrides when the coordinator
    // feeds input directly.
    const nitroActive = this.nitroLatch ?? (running && Boolean(state.nitroActive));
    const nitroAmt = nitroActive && audible
      ? clamp01(this.nitroLatch !== null ? this.nitroLevel : (state.boostLevel ?? 1))
      : 0;
    if (nitroActive && !this.wasNitro && audible) {
      this.thumpAt(now, 92, 0.22, 0.3, this.engineBus);
      this.burstAt(now, 0.28, 1600, 0.1, "bandpass", 1.2, this.engineBus);
    }
    this.wasNitro = nitroActive;
    if (this.nitroNoiseGain && this.nitroNoiseFilter) {
      this.nitroNoiseFilter.frequency.setTargetAtTime(
        700 + nitroAmt * 2100 + r * 500, now, 0.09);
      this.nitroNoiseGain.gain.setTargetAtTime(
        Math.max(0.0001, nitroAmt * 0.085), now, 0.08);
    }
    if (this.nitroHumOsc && this.nitroHumGain) {
      this.nitroHumOsc.frequency.setTargetAtTime(150 + nitroAmt * 130, now, 0.1);
      this.nitroHumGain.gain.setTargetAtTime(
        Math.max(0.0001, nitroAmt * 0.035), now, 0.09);
    }

    // Lift off event: throttle was recently high, now it is shut while
    // the engine is still spinning. Flutter, afterfire, spool dump.
    this.peakThrottle = Math.max(effThrottle, this.peakThrottle - step * 1.7);
    this.liftCooldown = Math.max(0, this.liftCooldown - step);
    if (
      running && this.liftCooldown <= 0 && this.peakThrottle > 0.5 &&
      effThrottle < 0.18 && rpmNorm > 0.38 && speed > 8
    ) {
      this.liftCooldown = 0.7;
      if (spec.turbo && this.spool > 0.32) this.blowOff(clamp(this.spool, 0, 1));
      this.spool *= 0.35;
      this.peakThrottle = effThrottle;
    }

    // Pops and bangs fire on the sim bang pulse rising edge, so
    // sound and flame land on the same event: lift, downshift,
    // loaded upshift cut, limiter, launch, overrun crackle. Strength
    // follows the pulse, density follows the car tune through the
    // sim cooldown. A short audio cooldown stops frame rate from
    // retriggering one pulse.
    this.bangCooldown = Math.max(0, this.bangCooldown - step);
    const bang = clamp(state.exhaustBang ?? 0, 0, 1);
    if (running && bang > 0.24 && bang > this.lastBang + 0.1 && this.bangCooldown <= 0) {
      this.bangCooldown = 0.055;
      const strength = 0.35 + bang * 0.95;
      this.afterfireAt(now + 0.008, strength);
      if (bang > 0.68 && Math.random() < 0.55 * spec.exhaustCrackle + 0.2) {
        this.afterfireAt(now + 0.07 + Math.random() * 0.09, strength * 0.55);
      }
    }
    this.lastBang = bang;
    this.lastPop = state.exhaustPop;

    // Gear change: cut the engine bus for the shift, clunk the linkage,
    // pop on a loaded upshift, crackle on a downshift.
    if (running && state.gear !== this.lastGear && state.gear > 0 && this.lastGear > 0) {
      const upshift = state.gear > this.lastGear;
      const cutSeconds = clamp(Math.max(spec.shiftSeconds, state.shiftTimer), 0.07, 0.3);
      // The sim engineLoad already dips through the shift envelope,
      // so this bus cut is punctuation on top, not the whole dip.
      // Floor 0.2 stacked both to about minus 18 dB and the engine
      // vanished; 0.42 keeps the cut readable at about minus 11 dB.
      this.shiftGain.gain.cancelScheduledValues(now);
      this.shiftGain.gain.setTargetAtTime(upshift ? 0.42 : 0.52, now, 0.01);
      this.shiftGain.gain.setTargetAtTime(1, now + cutSeconds, 0.024);
      this.shiftClunk(upshift ? 0.8 : 1);
    }
    this.lastGear = state.gear;

    // Hard cut rev limiter stutter near redline under power, driving
    // or free revving. Ignition cut floor via limiterGate, about
    // 13 Hz, with a pop on each free rev bounce.
    const atLimiter = audible && effThrottle > 0.65 &&
      (rpmNorm > 0.985 || freeRevLimiterHit ||
        (revActive && this.freeRevRpm > spec.redline * 0.93));
    if (atLimiter) {
      this.limiterPhase += step * 13;
      this.limiterGain.gain.setTargetAtTime(
        limiterGate(this.limiterPhase), now, 0.004);
      if (freeRevLimiterHit && this.bangCooldown <= 0) {
        this.bangCooldown = 0.07;
        this.afterfireAt(now + 0.01, 0.5 + Math.random() * 0.3);
      }
    } else {
      this.limiterPhase = 0;
      this.limiterGain.gain.setTargetAtTime(1, now, 0.03);
    }

    // Tire. Squeal needs slip and speed on a hard surface, scrub covers
    // wheelspin and loose spray, so a drift and a gravel slide differ.
    const loose = state.surface === "gravel" || state.surface === "dirt" || state.surface === "grass";
    const surf = this.surfaceSound;
    const speedFactor = running ? clamp(speed / 15, 0, 1) : 0;
    const skidAmount = clamp((state.feedbackSkid - 0.07) / 0.93, 0, 1);
    const squealFactor = surf ? surf.squeal : loose ? 0.22 : 1;
    const squeal = Math.pow(skidAmount, 1.55) * speedFactor * squealFactor * 0.95;
    this.tireSquealGain.gain.setTargetAtTime(Math.max(0.0001, squeal), now, 0.045);
    this.tireSquealFilter.frequency.setTargetAtTime(
      740 + skidAmount * 560 + Math.abs(state.slipAngle) * 320, now, 0.06
    );
    // Patter rides the scrub band: thrown stones and clods hitting the
    // arches, chopped at a rough rate so it reads as impacts, not hiss.
    // It only speaks while the spray system is actually throwing.
    const patter = surf
      ? surf.patter * (surf.sprayIntensity ?? 0) * speedFactor *
        (0.55 + 0.45 * Math.sin(now * 43) * Math.sin(now * 17.3)) * 0.16
      : 0;
    // Hard cap on the scrub bus. Skid plus wheelspin plus loose roll
    // times the surface scrub multiplier plus patter stacked past 1.2
    // gain on dirt, which masked the engine and ate all headroom.
    // Asphalt drift sits near 0.2, well under the cap, so only the
    // loose surface stack is trimmed.
    const scrub = Math.min(
      0.55,
      (skidAmount * 0.2 + clamp(state.wheelSlip, 0, 1) * 0.22 +
        (loose ? clamp(speed / 42, 0, 1) * 0.18 : 0)) * speedFactor *
        (surf ? surf.scrub : 1) + Math.max(0, patter)
    );
    this.tireScrubGain.gain.setTargetAtTime(Math.max(0.0001, scrub), now, 0.055);
    this.tireScrubFilter.frequency.setTargetAtTime(
      surf && surf.scrubHz > 0
        ? surf.scrubHz + skidAmount * 130
        : loose ? 430 : 560 + skidAmount * 420,
      now, 0.07
    );
    this.tirePan.pan.setTargetAtTime(clamp(state.slipAngle * 1.1, -0.55, 0.55), now, 0.09);
    if (this.brakeHissGain) {
      let heat = 0;
      if (state.brakeHeat) {
        for (let i = 0; i < state.brakeHeat.length; i++) {
          if (state.brakeHeat[i] > heat) heat = state.brakeHeat[i];
        }
      }
      const hiss = running
        ? clamp((heat - 0.55) / 0.45, 0, 1) * 0.05
          * (0.55 + 0.45 * clamp(1 - speed / 30, 0, 1))
        : 0.0001;
      this.brakeHissGain.gain.setTargetAtTime(Math.max(0.0001, hiss), now, 0.12);
    }

    // Wind grows with speed squared, road follows surface coarseness.
    this.windGain.gain.setTargetAtTime(
      running ? Math.min(0.2, Math.pow(speed / 58, 2) * 0.2) : 0.0001, now, 0.14
    );
    this.windFilter.frequency.setTargetAtTime(clamp(320 + speed * 24, 320, 1700), now, 0.12);
    const roadBase = surf
      ? 0.036 * surf.rumble
      : state.surface === "asphalt" ? 0.036 : state.surface === "concrete" ? 0.055 : 0.13;
    this.roadGain.gain.setTargetAtTime(
      running
        ? Math.min(
            0.11,
            roadBase * clamp(speed / 24, 0, 1) +
              (loose && !surf ? speed * 0.0008 : 0)
          )
        : 0.0001,
      now, 0.1
    );
    this.roadFilter.frequency.setTargetAtTime(loose ? 260 : 150 + speed * 2.2, now, 0.1);

    this.birdTimer -= step;
    if (this.birdTimer <= 0) {
      this.birdTimer = 7 + Math.random() * 14;
      if (speed < 26) this.birdChirp();
    }
  }

  uiClick(): void {
    if (!this.context || !this.master || this.muted) return;
    const ctx = this.context;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    const now = ctx.currentTime;
    osc.type = "sine";
    osc.frequency.setValueAtTime(720, now);
    osc.frequency.exponentialRampToValueAtTime(460, now + 0.07);
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(0.07, now + 0.008);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.09);
    osc.connect(gain).connect(this.master);
    osc.start(now);
    osc.stop(now + 0.1);
  }

  // Menu rev: shapes the live engine voice for about a second through
  // update, instead of firing one disconnected pop.
  revBlip(): void {
    if (!this.context || this.muted) return;
    this.revTimer = 0.95;
  }
}

export function clamp01(value: number): number {
  return Math.max(0, Math.min(1, value));
}
