import type { CarState } from "./sim/car.js";
import { getCarSpec, type CarSpec } from "./sim/cars.js";

// State driven synth audio. One engine voice whose firing rate, harmonic
// stack, turbo layer, and exhaust character follow the selected car spec.
// No audio files ship with the game.
export class SynthAudio {
  private context: AudioContext | null = null;
  private master: GainNode | null = null;
  private engineOsc: OscillatorNode | null = null;
  private engineSub: OscillatorNode | null = null;
  private engineHarm: OscillatorNode | null = null;
  private engineGain: GainNode | null = null;
  private engineFilter: BiquadFilterNode | null = null;
  private turboOsc: OscillatorNode | null = null;
  private turboGain: GainNode | null = null;
  private tireGain: GainNode | null = null;
  private tireFilter: BiquadFilterNode | null = null;
  private windGain: GainNode | null = null;
  private rumbleGain: GainNode | null = null;
  private seaGain: GainNode | null = null;
  private intakeGain: GainNode | null = null;
  private intakeFilter: BiquadFilterNode | null = null;
  private spaceSend: GainNode | null = null;
  private noiseBuffer: AudioBuffer | null = null;
  private spec: CarSpec = getCarSpec();
  private lastThrottle = 0;
  private lastGear = 1;
  private lastPop = 0;
  private birdTimer = 6;
  muted = false;
  volume = 0.72;

  setCar(spec: CarSpec): void {
    this.spec = spec;
    this.lastGear = 1;
  }

  async start(): Promise<void> {
    if (!this.context) {
      const AudioCtor = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new AudioCtor();
      this.context = ctx;
      this.master = ctx.createGain();
      this.master.gain.value = this.muted ? 0 : this.volume;
      const compressor = ctx.createDynamicsCompressor();
      compressor.threshold.value = -16;
      compressor.ratio.value = 6;
      compressor.attack.value = 0.004;
      compressor.release.value = 0.18;
      this.master.connect(compressor).connect(ctx.destination);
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
      spaceReturn.gain.value = 0.16;
      this.spaceSend = ctx.createGain();
      this.spaceSend.gain.value = 0.55;
      this.spaceSend.connect(convolver).connect(spaceReturn).connect(this.master);

      const noiseBuffer = ctx.createBuffer(1, ctx.sampleRate * 2, ctx.sampleRate);
      const data = noiseBuffer.getChannelData(0);
      let last = 0;
      for (let i = 0; i < data.length; i++) {
        const white = Math.random() * 2 - 1;
        last = last * 0.68 + white * 0.32;
        data[i] = last * 1.6;
      }
      this.noiseBuffer = noiseBuffer;
      const loopNoise = (rate: number) => {
        const src = ctx.createBufferSource();
        src.buffer = noiseBuffer;
        src.loop = true;
        src.playbackRate.value = rate;
        src.start();
        return src;
      };

      // Engine: saw fundamental, square sub octave, triangle harmonic.
      this.engineFilter = ctx.createBiquadFilter();
      this.engineFilter.type = "lowpass";
      this.engineFilter.frequency.value = 900;
      this.engineFilter.Q.value = 1.6;
      this.engineGain = ctx.createGain();
      this.engineGain.gain.value = 0.0001;
      this.engineOsc = ctx.createOscillator();
      this.engineOsc.type = "sawtooth";
      this.engineSub = ctx.createOscillator();
      this.engineSub.type = "square";
      this.engineHarm = ctx.createOscillator();
      this.engineHarm.type = "triangle";
      const subGain = ctx.createGain();
      subGain.gain.value = 0.5;
      const harmGain = ctx.createGain();
      harmGain.gain.value = 0.34;
      this.engineOsc.connect(this.engineFilter);
      this.engineSub.connect(subGain).connect(this.engineFilter);
      this.engineHarm.connect(harmGain).connect(this.engineFilter);
      this.engineFilter.connect(this.engineGain).connect(this.master);
      if (this.spaceSend) this.engineGain.connect(this.spaceSend);
      this.engineOsc.start();
      this.engineSub.start();
      this.engineHarm.start();

      // Turbo whistle, only audible on turbo cars under load.
      this.turboOsc = ctx.createOscillator();
      this.turboOsc.type = "sine";
      this.turboOsc.frequency.value = 2400;
      this.turboGain = ctx.createGain();
      this.turboGain.gain.value = 0.0001;
      this.turboOsc.connect(this.turboGain).connect(this.master);
      this.turboOsc.start();

      // Intake roar follows load and rpm, separate from exhaust harmonics.
      this.intakeFilter = ctx.createBiquadFilter();
      this.intakeFilter.type = "bandpass";
      this.intakeFilter.frequency.value = 620;
      this.intakeFilter.Q.value = 0.72;
      this.intakeGain = ctx.createGain();
      this.intakeGain.gain.value = 0.0001;
      loopNoise(0.86).connect(this.intakeFilter).connect(this.intakeGain).connect(this.master);
      if (this.spaceSend) this.intakeGain.connect(this.spaceSend);

      // Tire scrub and loose surface spray.
      this.tireFilter = ctx.createBiquadFilter();
      this.tireFilter.type = "bandpass";
      this.tireFilter.frequency.value = 950;
      this.tireFilter.Q.value = 0.8;
      this.tireGain = ctx.createGain();
      this.tireGain.gain.value = 0.0001;
      loopNoise(1).connect(this.tireFilter).connect(this.tireGain).connect(this.master);
      if (this.spaceSend) this.tireGain.connect(this.spaceSend);

      // Wind rush.
      const windFilter = ctx.createBiquadFilter();
      windFilter.type = "lowpass";
      windFilter.frequency.value = 480;
      this.windGain = ctx.createGain();
      this.windGain.gain.value = 0.0001;
      loopNoise(0.53).connect(windFilter).connect(this.windGain).connect(this.master);

      // Road rumble, stronger on coarse surfaces.
      const rumbleFilter = ctx.createBiquadFilter();
      rumbleFilter.type = "lowpass";
      rumbleFilter.frequency.value = 140;
      this.rumbleGain = ctx.createGain();
      this.rumbleGain.gain.value = 0.0001;
      loopNoise(0.31).connect(rumbleFilter).connect(this.rumbleGain).connect(this.master);

      // Sea and coastal wind ambience with a slow swell.
      const seaFilter = ctx.createBiquadFilter();
      seaFilter.type = "bandpass";
      seaFilter.frequency.value = 420;
      seaFilter.Q.value = 0.45;
      this.seaGain = ctx.createGain();
      this.seaGain.gain.value = 0.012;
      loopNoise(0.22).connect(seaFilter).connect(this.seaGain).connect(this.master);
      if (this.spaceSend) this.seaGain.connect(this.spaceSend);
      const lfo = ctx.createOscillator();
      lfo.frequency.value = 0.07;
      const lfoGain = ctx.createGain();
      lfoGain.gain.value = 0.006;
      lfo.connect(lfoGain).connect(this.seaGain.gain);
      lfo.start();
    }
    if (this.context.state === "suspended") await this.context.resume();
  }

  setMuted(muted: boolean): void {
    this.muted = muted;
    if (this.context && this.master) {
      this.master.gain.setTargetAtTime(muted ? 0 : this.volume, this.context.currentTime, 0.05);
    }
  }

  setVolume(volume: number): void {
    this.volume = Math.max(0, Math.min(1, volume));
    if (this.context && this.master && !this.muted) {
      this.master.gain.setTargetAtTime(this.volume, this.context.currentTime, 0.05);
    }
  }

  private burst(duration: number, filterFreq: number, gainValue: number, type: BiquadFilterType = "lowpass"): void {
    if (!this.context || !this.master || !this.noiseBuffer || this.muted) return;
    const ctx = this.context;
    const src = ctx.createBufferSource();
    src.buffer = this.noiseBuffer;
    src.playbackRate.value = 0.7 + Math.random() * 0.7;
    const filter = ctx.createBiquadFilter();
    filter.type = type;
    filter.frequency.value = filterFreq;
    const gain = ctx.createGain();
    const now = ctx.currentTime;
    gain.gain.setValueAtTime(gainValue, now);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + duration);
    src.connect(filter).connect(gain).connect(this.master);
    src.start(now, Math.random() * 1.2);
    src.stop(now + duration + 0.02);
  }

  collision(intensity: number): void {
    const amount = Math.max(0, Math.min(1, intensity));
    if (amount < 0.04) return;
    this.burst(0.22 + amount * 0.2, 320 + amount * 500, 0.12 + amount * 0.3);
    this.burst(0.09, 2400, 0.05 + amount * 0.1, "highpass");
  }

  private exhaustPop(strength = 1): void {
    this.burst(0.07, 700 + Math.random() * 500, 0.10 * strength);
    if (Math.random() < 0.6) {
      window.setTimeout(() => this.burst(0.05, 900, 0.06 * strength), 55 + Math.random() * 70);
    }
  }

  private blowOff(): void {
    this.burst(0.28, 3400, 0.055, "bandpass");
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
    gain.gain.exponentialRampToValueAtTime(0.018, now + 0.03);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.2);
    osc.connect(gain).connect(this.master);
    osc.start(now);
    osc.stop(now + 0.22);
  }

  update(state: CarState, throttle: number, running: boolean, dt = 1 / 60): void {
    if (!this.context || !this.engineOsc || !this.engineSub || !this.engineHarm || !this.engineGain ||
        !this.engineFilter || !this.tireGain || !this.tireFilter || !this.windGain || !this.rumbleGain ||
        !this.turboOsc || !this.turboGain) return;
    const ctx = this.context;
    const now = ctx.currentTime;
    const spec = this.spec;
    const speed = Math.hypot(state.forwardSpeed, state.sideSpeed);
    const rpm = Math.max(spec.idleRpm * 0.8, state.rpm);
    const firingHz = Math.max(24, (rpm / 60) * (spec.cylinders / 2) * spec.audioPitch);
    const load = running ? throttle : 0;

    this.engineOsc.frequency.setTargetAtTime(firingHz, now, 0.03);
    this.engineSub.frequency.setTargetAtTime(firingHz * 0.5 + 1.5, now, 0.03);
    this.engineHarm.frequency.setTargetAtTime(firingHz * 2.02, now, 0.03);
    const brightness = 520 + rpm * (0.30 + spec.audioRoughness * 0.16) + load * 1250;
    this.engineFilter.frequency.setTargetAtTime(brightness, now, 0.05);
    this.engineFilter.Q.setTargetAtTime(1.1 + spec.audioRoughness * 1.3 + load * 0.7, now, 0.08);
    const engineLevel = running
      ? 0.030 + load * 0.082 + Math.min(0.028, speed * 0.00045) + (state.nitroActive ? 0.018 : 0)
      : 0.0001;
    this.engineGain.gain.setTargetAtTime(engineLevel, now, 0.06);

    if (this.intakeGain && this.intakeFilter) {
      const intakeLevel = running ? load * (0.010 + Math.min(0.030, rpm / spec.redline * 0.030)) : 0.0001;
      this.intakeGain.gain.setTargetAtTime(Math.max(0.0001, intakeLevel), now, 0.07);
      this.intakeFilter.frequency.setTargetAtTime(420 + rpm * 0.16 + load * 520, now, 0.08);
    }
    const boostLoad = spec.turbo && running ? load * Math.min(1, rpm / (spec.redline * 0.72)) : 0;
    this.turboOsc.frequency.setTargetAtTime(1900 + boostLoad * 2600 + rpm * 0.12, now, 0.09);
    this.turboGain.gain.setTargetAtTime(0.0001 + boostLoad * 0.016, now, 0.09);
    if (spec.turbo && running && this.lastThrottle > 0.65 && throttle < 0.18 && rpm > spec.redline * 0.45) {
      this.blowOff();
      this.exhaustPop(0.8);
    }

    if (running && state.gear !== this.lastGear && state.gear > 0 && this.lastGear > 0) {
      this.exhaustPop(state.gear > this.lastGear ? 0.7 : 1);
    }
    this.lastGear = state.gear;
    const pop = (state as unknown as { exhaustPop?: number }).exhaustPop ?? 0;
    if (running && pop > 0.55 && this.lastPop <= 0.55) this.exhaustPop(Math.min(1.3, pop));
    this.lastPop = pop;
    this.lastThrottle = throttle;

    const loose = state.surface === "gravel" || state.surface === "dirt" || state.surface === "grass";
    const scrub = running
      ? Math.max(0, Math.min(0.20, (state.skid - 0.10) * 0.20 + (loose ? Math.min(0.085, speed * 0.0024) : 0)))
      : 0;
    this.tireGain.gain.setTargetAtTime(Math.max(0.0001, scrub), now, 0.055);
    this.tireFilter.frequency.setTargetAtTime(loose ? 480 : 980 + state.skid * 720, now, 0.08);
    this.windGain.gain.setTargetAtTime(running ? Math.min(0.085, speed * speed * 0.000038) : 0.0001, now, 0.12);
    const rumbleBase = state.surface === "asphalt" ? 0.010 : state.surface === "concrete" ? 0.016 : 0.045;
    this.rumbleGain.gain.setTargetAtTime(
      running ? Math.min(0.09, rumbleBase * Math.min(1, speed / 22) + (loose ? speed * 0.0009 : 0)) : 0.0001,
      now, 0.1
    );

    this.birdTimer -= dt;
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
    gain.gain.setValueAtTime(0.07, now);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.09);
    osc.connect(gain).connect(this.master);
    osc.start(now);
    osc.stop(now + 0.1);
  }

  revBlip(): void {
    if (!this.context || this.muted) return;
    this.exhaustPop(0.55);
  }
}

export function clamp01(value: number): number {
  return Math.max(0, Math.min(1, value));
}
