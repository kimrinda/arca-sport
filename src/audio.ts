import type { CarState } from "./sim/car.js";

export class SynthAudio {
  private context: AudioContext | null = null;
  private master: GainNode | null = null;
  private engineOsc: OscillatorNode | null = null;
  private engineOsc2: OscillatorNode | null = null;
  private engineGain: GainNode | null = null;
  private engineFilter: BiquadFilterNode | null = null;
  private noiseGain: GainNode | null = null;
  private noiseFilter: BiquadFilterNode | null = null;
  private windGain: GainNode | null = null;
  muted = false;

  async start(): Promise<void> {
    if (!this.context) {
      const AudioCtor = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      this.context = new AudioCtor();
      const ctx = this.context;
      this.master = ctx.createGain();
      this.master.gain.value = this.muted ? 0 : 0.72;
      const compressor = ctx.createDynamicsCompressor();
      compressor.threshold.value = -18;
      compressor.ratio.value = 5;
      this.master.connect(compressor).connect(ctx.destination);

      this.engineFilter = ctx.createBiquadFilter();
      this.engineFilter.type = "lowpass";
      this.engineFilter.frequency.value = 900;
      this.engineFilter.Q.value = 1.4;
      this.engineGain = ctx.createGain();
      this.engineGain.gain.value = 0.0001;
      this.engineOsc = ctx.createOscillator();
      this.engineOsc.type = "sawtooth";
      this.engineOsc2 = ctx.createOscillator();
      this.engineOsc2.type = "square";
      const subGain = ctx.createGain();
      subGain.gain.value = 0.42;
      this.engineOsc.connect(this.engineFilter);
      this.engineOsc2.connect(subGain).connect(this.engineFilter);
      this.engineFilter.connect(this.engineGain).connect(this.master);
      this.engineOsc.start();
      this.engineOsc2.start();

      const noiseBuffer = ctx.createBuffer(1, ctx.sampleRate * 2, ctx.sampleRate);
      const data = noiseBuffer.getChannelData(0);
      let last = 0;
      for (let i = 0; i < data.length; i++) {
        const white = Math.random() * 2 - 1;
        last = last * 0.72 + white * 0.28;
        data[i] = last;
      }
      const noise = ctx.createBufferSource();
      noise.buffer = noiseBuffer;
      noise.loop = true;
      this.noiseFilter = ctx.createBiquadFilter();
      this.noiseFilter.type = "bandpass";
      this.noiseFilter.frequency.value = 850;
      this.noiseFilter.Q.value = 0.7;
      this.noiseGain = ctx.createGain();
      this.noiseGain.gain.value = 0.0001;
      noise.connect(this.noiseFilter).connect(this.noiseGain).connect(this.master);
      noise.start();

      const wind = ctx.createBufferSource();
      wind.buffer = noiseBuffer;
      wind.loop = true;
      wind.playbackRate.value = 0.53;
      const windFilter = ctx.createBiquadFilter();
      windFilter.type = "lowpass";
      windFilter.frequency.value = 520;
      this.windGain = ctx.createGain();
      this.windGain.gain.value = 0.0001;
      wind.connect(windFilter).connect(this.windGain).connect(this.master);
      wind.start();
    }
    if (this.context.state === "suspended") await this.context.resume();
  }

  setMuted(muted: boolean): void {
    this.muted = muted;
    if (this.context && this.master) {
      this.master.gain.setTargetAtTime(muted ? 0 : 0.72, this.context.currentTime, 0.05);
    }
  }

  update(state: CarState, throttle: number, running: boolean): void {
    if (!this.context || !this.engineOsc || !this.engineOsc2 || !this.engineGain || !this.engineFilter || !this.noiseGain || !this.noiseFilter || !this.windGain) return;
    const now = this.context.currentTime;
    const speed = Math.hypot(state.forwardSpeed, state.sideSpeed);
    const firingHz = Math.max(28, state.rpm / 60 * 2.5);
    this.engineOsc.frequency.setTargetAtTime(firingHz, now, 0.035);
    this.engineOsc2.frequency.setTargetAtTime(firingHz * 0.5 + 2, now, 0.035);
    this.engineFilter.frequency.setTargetAtTime(620 + state.rpm * 0.34 + throttle * 900, now, 0.05);
    this.engineGain.gain.setTargetAtTime(running ? 0.035 + throttle * 0.075 + Math.min(0.025, speed * 0.0005) : 0.0001, now, 0.07);

    const loose = state.surface === "gravel" || state.surface === "dirt" || state.surface === "grass";
    const scrub = running ? clamp01((state.skid - 0.12) * 0.16 + (loose ? Math.min(0.075, speed * 0.0022) : 0)) : 0;
    this.noiseGain.gain.setTargetAtTime(Math.max(0.0001, scrub), now, 0.06);
    this.noiseFilter.frequency.setTargetAtTime(loose ? 520 : 1050 + state.skid * 650, now, 0.08);
    this.windGain.gain.setTargetAtTime(running ? Math.min(0.075, speed * speed * 0.000035) : 0.0001, now, 0.12);
  }

  uiClick(): void {
    if (!this.context || !this.master || this.muted) return;
    const ctx = this.context;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "sine";
    osc.frequency.setValueAtTime(660, ctx.currentTime);
    osc.frequency.exponentialRampToValueAtTime(440, ctx.currentTime + 0.07);
    gain.gain.setValueAtTime(0.08, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + 0.09);
    osc.connect(gain).connect(this.master);
    osc.start();
    osc.stop(ctx.currentTime + 0.1);
  }
}

function clamp01(value: number): number {
  return Math.max(0, Math.min(1, value));
}
