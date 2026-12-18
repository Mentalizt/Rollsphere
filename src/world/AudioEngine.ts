import {
  AudioSettings,
  computeRollingAudioParams,
  findTrimmedLoopBounds,
  loadAudioSettings,
  saveAudioSettings,
} from './audioSettings';
import type { ObstacleKind } from './terrainMath';

const BASE_URL = (import.meta.env?.BASE_URL ?? '/').replace(/\/?$/, '/');
const AMBIENT_MUSIC_URL = `${BASE_URL}assets/aistudio/ambient_dedb21d9.mp3`;
const ROLLING_SFX_URL = `${BASE_URL}assets/aistudio/rolling_4fcd7b4a.mp3`;

interface LoopBufferData {
  buffer: AudioBuffer;
  loopStart: number;
  loopEnd: number;
}

const PENTATONIC_RATIOS = [1, 1.125, 1.25, 1.5, 1.667, 2.0, 2.25, 2.5];

export class AudioEngine {
  private settings: AudioSettings = loadAudioSettings();

  private ctx: AudioContext | null = null;
  private musicGain: GainNode | null = null;
  private sfxGain: GainNode | null = null;
  private sfxCompressor: DynamicsCompressorNode | null = null;

  private rollingGain: GainNode | null = null;
  private rollingFilter: BiquadFilterNode | null = null;
  private rollingSource: AudioBufferSourceNode | null = null;
  private rollingActive = false;
  private rollingAirborneSec = 0;

  private rainGain: GainNode | null = null;
  private rainSource: AudioBufferSourceNode | null = null;
  private noiseBuffer: AudioBuffer | null = null;

  private ambientData: LoopBufferData | null = null;
  private rollingData: LoopBufferData | null = null;
  private ambientSource: AudioBufferSourceNode | null = null;
  private buffersLoading = false;
  private unlocked = false;
  private disposed = false;

  // Cooldown timestamps (performance.now ms) to prevent audio spam
  private lastOrbTime = 0;
  private orbCombo = 0;
  private lastBumpTime = 0;
  private lastPlantSmashTime = 0;
  private lastTreeSmashTime = 0;
  private lastRockSmashTime = 0;
  private lastBallColTime = 0;
  private lastMeteorSpawnTime = 0;
  private lastMeteorImpactTime = 0;

  private readonly handleUnlockGesture = (): void => {
    if (this.disposed) return;
    this.ensureContextAndResume();
  };

  private readonly handleVisibilityChange = (): void => {
    if (this.disposed || !this.ctx) return;
    if (document.hidden) {
      this.stopAndResetRolling();
      if (this.ctx.state === 'running') {
        void this.ctx.suspend().catch(() => {});
      }
    } else if (this.unlocked && this.ctx.state === 'suspended') {
      void this.ctx.resume().catch(() => {});
    }
  };

  constructor() {
    if (typeof window !== 'undefined') {
      window.addEventListener('pointerdown', this.handleUnlockGesture, { capture: true, passive: true });
      window.addEventListener('touchstart', this.handleUnlockGesture, { capture: true, passive: true });
      window.addEventListener('keydown', this.handleUnlockGesture, { capture: true, passive: true });
      window.addEventListener('click', this.handleUnlockGesture, { capture: true, passive: true });
      document.addEventListener('visibilitychange', this.handleVisibilityChange);
    }
  }

  public getSettings(): AudioSettings {
    return { ...this.settings };
  }

  public updateSettings(partial: Partial<AudioSettings>): AudioSettings {
    this.settings = saveAudioSettings({ ...this.settings, ...partial });
    this.applyVolumeGains();
    return this.getSettings();
  }

  public unlock(): void {
    if (!this.disposed) {
      this.ensureContextAndResume();
    }
  }

  private ensureContextAndResume(): AudioContext | null {
    if (this.disposed || typeof window === 'undefined') return null;
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return null;

    if (!this.ctx) {
      try {
        const ctx = new AudioCtx();
        this.ctx = ctx;

        // Separate music bus (only controlled by musicVolume)
        const musicGain = ctx.createGain();
        musicGain.gain.value = this.settings.musicVolume;
        musicGain.connect(ctx.destination);
        this.musicGain = musicGain;

        // SFX bus with gentle compressor (controlled solely by soundVolume)
        const compressor = ctx.createDynamicsCompressor();
        compressor.threshold.value = -14;
        compressor.knee.value = 18;
        compressor.ratio.value = 6;
        compressor.attack.value = 0.004;
        compressor.release.value = 0.14;
        compressor.connect(ctx.destination);
        this.sfxCompressor = compressor;

        const sfxGain = ctx.createGain();
        sfxGain.gain.value = this.settings.soundVolume;
        sfxGain.connect(compressor);
        this.sfxGain = sfxGain;

        // Rolling filter -> rollingGain -> sfxGain
        const rollingFilter = ctx.createBiquadFilter();
        rollingFilter.type = 'lowpass';
        rollingFilter.frequency.value = 2000;
        rollingFilter.Q.value = 0.65;

        const rollingGain = ctx.createGain();
        rollingGain.gain.value = 0;
        rollingFilter.connect(rollingGain);
        rollingGain.connect(sfxGain);
        this.rollingFilter = rollingFilter;
        this.rollingGain = rollingGain;

        // Rain ambience chain
        this.noiseBuffer = this.createNoiseBuffer(ctx, 3.0);
        const rainFilter = ctx.createBiquadFilter();
        rainFilter.type = 'bandpass';
        rainFilter.frequency.value = 1350;
        rainFilter.Q.value = 0.55;

        const rainGain = ctx.createGain();
        rainGain.gain.value = 0;
        rainFilter.connect(rainGain);
        rainGain.connect(sfxGain);
        this.rainGain = rainGain;

        const rainSource = ctx.createBufferSource();
        rainSource.buffer = this.noiseBuffer;
        rainSource.loop = true;
        rainSource.connect(rainFilter);
        rainSource.start(0);
        this.rainSource = rainSource;

        void this.loadAudioAssets();
      } catch {
        return null;
      }
    }

    if (this.ctx.state === 'suspended') {
      void this.ctx
        .resume()
        .then(() => {
          this.unlocked = true;
          this.startAmbientIfReady();
        })
        .catch(() => {});
    } else if (this.ctx.state === 'running') {
      this.unlocked = true;
      this.startAmbientIfReady();
    }

    return this.ctx;
  }

  private createNoiseBuffer(ctx: AudioContext, durationSec: number): AudioBuffer {
    const length = Math.max(1, Math.floor(ctx.sampleRate * durationSec));
    const buffer = ctx.createBuffer(1, length, ctx.sampleRate);
    const data = buffer.getChannelData(0);
    // Warm pink-tinted noise so rain/impacts sound natural instead of harsh static
    let b0 = 0;
    let b1 = 0;
    let b2 = 0;
    let b3 = 0;
    for (let i = 0; i < length; i++) {
      const white = Math.random() * 2 - 1;
      b0 = 0.99765 * b0 + white * 0.099046;
      b1 = 0.963 * b1 + white * 0.2965164;
      b2 = 0.57 * b2 + white * 1.0526913;
      const pink = (b0 + b1 + b2 + b3 + white * 0.1848) * 0.18;
      b3 = white * 0.115926;
      data[i] = Math.max(-1, Math.min(1, pink));
    }
    return buffer;
  }

  private async loadAudioAssets(): Promise<void> {
    if (this.buffersLoading || !this.ctx || this.disposed) return;
    this.buffersLoading = true;

    const loadOne = async (url: string): Promise<LoopBufferData | null> => {
      if (!this.ctx || this.disposed) return null;
      try {
        const res = await fetch(url);
        if (!res.ok) return null;
        const arr = await res.arrayBuffer();
        if (!this.ctx || this.disposed) return null;
        const buffer = await this.ctx.decodeAudioData(arr);
        const channel = buffer.getChannelData(0);
        const bounds = findTrimmedLoopBounds(channel, buffer.sampleRate);
        return { buffer, ...bounds };
      } catch {
        return null;
      }
    };

    const [ambient, rolling] = await Promise.all([
      loadOne(AMBIENT_MUSIC_URL),
      loadOne(ROLLING_SFX_URL),
    ]);
    if (this.disposed) return;

    this.ambientData = ambient;
    this.rollingData = rolling;
    this.startAmbientIfReady();
  }

  private startAmbientIfReady(): void {
    if (
      this.disposed ||
      !this.ctx ||
      !this.musicGain ||
      !this.ambientData ||
      this.ambientSource ||
      this.ctx.state !== 'running'
    ) {
      return;
    }

    try {
      const src = this.ctx.createBufferSource();
      src.buffer = this.ambientData.buffer;
      src.loop = true;
      src.loopStart = this.ambientData.loopStart;
      src.loopEnd = this.ambientData.loopEnd;
      src.connect(this.musicGain);

      const now = this.ctx.currentTime;
      this.musicGain.gain.cancelScheduledValues(now);
      this.musicGain.gain.setValueAtTime(0.0001, now);
      this.musicGain.gain.linearRampToValueAtTime(this.settings.musicVolume, now + 0.55);

      src.start(0, this.ambientData.loopStart);
      this.ambientSource = src;
    } catch {
      // Ignore if context closed mid-start
    }
  }

  private applyVolumeGains(): void {
    if (!this.ctx) return;
    const now = this.ctx.currentTime;
    if (this.musicGain) {
      this.musicGain.gain.setTargetAtTime(this.settings.musicVolume, now, 0.03);
    }
    if (this.sfxGain) {
      this.sfxGain.gain.setTargetAtTime(this.settings.soundVolume, now, 0.025);
    }
    if (this.settings.soundVolume <= 0.002) {
      this.stopAndResetRolling();
    }
  }

  public stopAndResetRolling(): void {
    if (this.rollingGain && this.ctx) {
      const now = this.ctx.currentTime;
      this.rollingGain.gain.cancelScheduledValues(now);
      this.rollingGain.gain.setTargetAtTime(0, now, 0.025);
    }
    if (this.rollingSource) {
      const src = this.rollingSource;
      this.rollingSource = null;
      try {
        // Stop cleanly slightly after fade-out so there is zero pop, and reset playback position
        const stopAt = this.ctx ? this.ctx.currentTime + 0.05 : 0;
        src.stop(stopAt);
        window.setTimeout(() => {
          try {
            src.disconnect();
          } catch {
            // Ignore already disconnected
          }
        }, 70);
      } catch {
        // Ignore if already stopped
      }
    }
    this.rollingActive = false;
  }

  public updateFrame(params: {
    dt: number;
    speed: number;
    grounded: boolean;
    ballRadius: number;
    paused: boolean;
    localRainIntensity: number;
  }): void {
    if (this.disposed || !this.ctx || this.ctx.state !== 'running') return;
    const now = this.ctx.currentTime;

    if (params.grounded) {
      this.rollingAirborneSec = 0;
    } else {
      this.rollingAirborneSec += params.dt;
    }

    // Update rain ambience smoothly (controlled by soundVolume via sfxGain)
    if (this.rainGain) {
      const targetRain = Math.max(0, Math.min(1, params.localRainIntensity)) * 0.28;
      this.rainGain.gain.setTargetAtTime(targetRain, now, 0.14);
    }

    // Update rolling MP3 loop (starts from offset 0 whenever resuming from stop)
    if (this.settings.soundVolume <= 0.002) {
      if (this.rollingActive) this.stopAndResetRolling();
      return;
    }

    const rParams = computeRollingAudioParams(
      params.speed,
      params.grounded,
      params.ballRadius,
      this.rollingActive,
      this.rollingAirborneSec,
      params.paused,
    );

    if (rParams.shouldStop) {
      this.stopAndResetRolling();
      return;
    }

    if (rParams.shouldStart && this.rollingData && this.rollingFilter && this.rollingGain) {
      try {
        const src = this.ctx.createBufferSource();
        src.buffer = this.rollingData.buffer;
        src.loop = true;
        src.loopStart = this.rollingData.loopStart;
        src.loopEnd = this.rollingData.loopEnd;
        src.playbackRate.setValueAtTime(rParams.playbackRate, now);
        src.connect(this.rollingFilter);
        // Start explicitly from the beginning of the audio file (top durursa baştan)
        src.start(0, this.rollingData.loopStart);
        this.rollingSource = src;
        this.rollingActive = true;
      } catch {
        this.rollingActive = false;
      }
    }

    if (this.rollingActive && this.rollingSource && this.rollingGain && this.rollingFilter) {
      this.rollingGain.gain.setTargetAtTime(rParams.gain, now, 0.045);
      this.rollingSource.playbackRate.setTargetAtTime(rParams.playbackRate, now, 0.06);
      this.rollingFilter.frequency.setTargetAtTime(rParams.lowpassHz, now, 0.06);
    }
  }

  private readyForSfx(): AudioContext | null {
    if (this.disposed || this.settings.soundVolume <= 0.002) return null;
    if (!this.ctx || !this.sfxGain || this.ctx.state !== 'running') return null;
    return this.ctx;
  }

  public playUiClick(): void {
    const ctx = this.ensureContextAndResume();
    if (!ctx || !this.sfxGain || this.settings.soundVolume <= 0.002 || ctx.state !== 'running') return;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(640, now);
    osc.frequency.exponentialRampToValueAtTime(380, now + 0.035);
    g.gain.setValueAtTime(0.14, now);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.04);
    osc.connect(g);
    g.connect(this.sfxGain);
    osc.start(now);
    osc.stop(now + 0.045);
  }

  public playOrbCollect(ballRadius: number): void {
    const ctx = this.readyForSfx();
    if (!ctx || !this.sfxGain) return;
    const perfNow = performance.now();
    if (perfNow - this.lastOrbTime < 40) return;

    if (perfNow - this.lastOrbTime < 1400) {
      this.orbCombo = Math.min(PENTATONIC_RATIOS.length - 1, this.orbCombo + 1);
    } else {
      this.orbCombo = 0;
    }
    this.lastOrbTime = perfNow;

    const now = ctx.currentTime;
    const sizeScale = Math.max(0.72, 1 / (1 + Math.max(0, ballRadius - 1) * 0.025));
    const baseFreq = 523.25 * PENTATONIC_RATIOS[this.orbCombo] * sizeScale;

    const osc1 = ctx.createOscillator();
    const osc2 = ctx.createOscillator();
    const g = ctx.createGain();

    osc1.type = 'sine';
    osc1.frequency.setValueAtTime(baseFreq, now);
    osc1.frequency.exponentialRampToValueAtTime(baseFreq * 1.18, now + 0.09);

    osc2.type = 'triangle';
    osc2.frequency.setValueAtTime(baseFreq * 1.5, now);
    osc2.frequency.exponentialRampToValueAtTime(baseFreq * 2.0, now + 0.14);

    g.gain.setValueAtTime(0.001, now);
    g.gain.linearRampToValueAtTime(0.145, now + 0.012);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.22);

    osc1.connect(g);
    osc2.connect(g);
    g.connect(this.sfxGain);

    osc1.start(now);
    osc2.start(now);
    osc1.stop(now + 0.23);
    osc2.stop(now + 0.23);
  }

  public playObstacleBump(kind: ObstacleKind | null, impactSpeed: number, ballRadius: number): void {
    const ctx = this.readyForSfx();
    if (!ctx || !this.sfxGain) return;
    const perfNow = performance.now();
    if (perfNow - this.lastBumpTime < 110) return;
    const intensity = Math.max(0.24, Math.min(1, impactSpeed / 11));
    if (impactSpeed < 0.6) return;
    this.lastBumpTime = perfNow;

    const now = ctx.currentTime;
    const sizePitch = Math.max(0.6, 1 / (1 + Math.max(0, ballRadius - 1) * 0.04));

    // Low body thud
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    if (kind === 'rock') {
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(205 * sizePitch, now);
      osc.frequency.exponentialRampToValueAtTime(52 * sizePitch, now + 0.11);
    } else {
      osc.type = 'sine';
      osc.frequency.setValueAtTime(150 * sizePitch, now);
      osc.frequency.exponentialRampToValueAtTime(46 * sizePitch, now + 0.12);
    }
    g.gain.setValueAtTime(0.38 * intensity, now);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.14);
    osc.connect(g);
    g.connect(this.sfxGain);
    osc.start(now);
    osc.stop(now + 0.15);

    // Crisp transient knock
    if (this.noiseBuffer) {
      const nSrc = ctx.createBufferSource();
      nSrc.buffer = this.noiseBuffer;
      const filt = ctx.createBiquadFilter();
      filt.type = 'bandpass';
      filt.frequency.value = kind === 'rock' ? 1050 * sizePitch : 520 * sizePitch;
      filt.Q.value = kind === 'rock' ? 2.4 : 1.3;

      const ng = ctx.createGain();
      ng.gain.setValueAtTime(0.30 * intensity, now);
      ng.gain.exponentialRampToValueAtTime(0.001, now + 0.075);

      nSrc.connect(filt);
      filt.connect(ng);
      ng.connect(this.sfxGain);
      nSrc.start(now, Math.random() * 1.5, 0.085);
    }
  }

  public playObstacleSmash(kind: ObstacleKind, height: number, attenuation = 1): void {
    const ctx = this.readyForSfx();
    if (!ctx || !this.sfxGain || attenuation <= 0.04) return;
    const perfNow = performance.now();
    if (kind === 'plant') {
      if (perfNow - this.lastPlantSmashTime < 45) return;
      this.lastPlantSmashTime = perfNow;
    } else if (kind === 'tree') {
      if (perfNow - this.lastTreeSmashTime < 65) return;
      this.lastTreeSmashTime = perfNow;
    } else {
      if (perfNow - this.lastRockSmashTime < 65) return;
      this.lastRockSmashTime = perfNow;
    }

    const now = ctx.currentTime;
    const vol = Math.max(0.06, Math.min(1, attenuation));
    const hNorm = Math.max(0.2, Math.min(1.4, height / 28));

    if (kind === 'plant') {
      // Soft stem snap + multi-band organic foliage crush & leaf swish
      const stem = ctx.createOscillator();
      const stemG = ctx.createGain();
      stem.type = 'triangle';
      stem.frequency.setValueAtTime(420 + Math.random() * 120, now);
      stem.frequency.exponentialRampToValueAtTime(125, now + 0.036);
      stemG.gain.setValueAtTime(0.10 * vol, now);
      stemG.gain.exponentialRampToValueAtTime(0.001, now + 0.042);
      stem.connect(stemG);
      stemG.connect(this.sfxGain);
      stem.start(now);
      stem.stop(now + 0.048);

      if (this.noiseBuffer) {
        // High crispy leaf swish
        const hiSrc = ctx.createBufferSource();
        hiSrc.buffer = this.noiseBuffer;
        const hiFilt = ctx.createBiquadFilter();
        hiFilt.type = 'bandpass';
        hiFilt.frequency.setValueAtTime(2450 + Math.random() * 550, now);
        hiFilt.frequency.exponentialRampToValueAtTime(920, now + 0.13);
        hiFilt.Q.value = 1.25;
        const hiG = ctx.createGain();
        hiG.gain.setValueAtTime(0.22 * vol, now);
        hiG.gain.exponentialRampToValueAtTime(0.001, now + 0.14);
        hiSrc.connect(hiFilt);
        hiFilt.connect(hiG);
        hiG.connect(this.sfxGain);
        hiSrc.start(now, Math.random() * 1.8, 0.15);

        // Mid organic stem/foliage crunch with subtle second twig rustle
        const midSrc = ctx.createBufferSource();
        midSrc.buffer = this.noiseBuffer;
        const midFilt = ctx.createBiquadFilter();
        midFilt.type = 'bandpass';
        midFilt.frequency.setValueAtTime(880 + Math.random() * 240, now + 0.014);
        midFilt.frequency.exponentialRampToValueAtTime(380, now + 0.15);
        midFilt.Q.value = 1.5;
        const midG = ctx.createGain();
        midG.gain.setValueAtTime(0.001, now);
        midG.gain.linearRampToValueAtTime(0.17 * vol, now + 0.018);
        midG.gain.exponentialRampToValueAtTime(0.001, now + 0.16);
        midSrc.connect(midFilt);
        midFilt.connect(midG);
        midG.connect(this.sfxGain);
        midSrc.start(now + 0.01, Math.random() * 1.8, 0.16);
      }
      return;
    }

    if (kind === 'tree') {
      // 1. Sharp woody snap transient
      const snapOsc = ctx.createOscillator();
      const snapG = ctx.createGain();
      snapOsc.type = 'triangle';
      snapOsc.frequency.setValueAtTime(310 / (0.82 + 0.22 * hNorm), now);
      snapOsc.frequency.exponentialRampToValueAtTime(72, now + 0.09);
      snapG.gain.setValueAtTime(0.36 * vol, now);
      snapG.gain.exponentialRampToValueAtTime(0.001, now + 0.10);
      snapOsc.connect(snapG);
      snapG.connect(this.sfxGain);
      snapOsc.start(now);
      snapOsc.stop(now + 0.11);

      // 2. Heavy timber trunk thud
      const trunkOsc = ctx.createOscillator();
      const trunkG = ctx.createGain();
      trunkOsc.type = 'sine';
      trunkOsc.frequency.setValueAtTime(122 / (0.75 + 0.3 * hNorm), now + 0.015);
      trunkOsc.frequency.exponentialRampToValueAtTime(34, now + 0.25);
      trunkG.gain.setValueAtTime(0.001, now);
      trunkG.gain.linearRampToValueAtTime(0.42 * vol, now + 0.025);
      trunkG.gain.exponentialRampToValueAtTime(0.001, now + 0.27);
      trunkOsc.connect(trunkG);
      trunkG.connect(this.sfxGain);
      trunkOsc.start(now + 0.01);
      trunkOsc.stop(now + 0.28);

      if (this.noiseBuffer) {
        // 3. Staggered wood splinter cracks (3 distinct snaps)
        const splinterOffsets = [0, 0.024, 0.062];
        const splinterFreqs = [1650, 960, 720];
        for (let i = 0; i < splinterOffsets.length; i++) {
          const t = now + splinterOffsets[i];
          const sSrc = ctx.createBufferSource();
          sSrc.buffer = this.noiseBuffer;
          const sFilt = ctx.createBiquadFilter();
          sFilt.type = 'bandpass';
          sFilt.frequency.setValueAtTime(splinterFreqs[i] * (0.9 + Math.random() * 0.2), t);
          sFilt.Q.value = 2.3;
          const sGain = ctx.createGain();
          sGain.gain.setValueAtTime((0.36 - i * 0.08) * vol, t);
          sGain.gain.exponentialRampToValueAtTime(0.001, t + 0.055);
          sSrc.connect(sFilt);
          sFilt.connect(sGain);
          sGain.connect(this.sfxGain);
          sSrc.start(t, Math.random() * 1.8, 0.065);
        }

        // 4. Cascading leaf canopy scatter
        const leafSrc = ctx.createBufferSource();
        leafSrc.buffer = this.noiseBuffer;
        const leafFilt = ctx.createBiquadFilter();
        leafFilt.type = 'bandpass';
        leafFilt.frequency.setValueAtTime(1950, now + 0.02);
        leafFilt.frequency.exponentialRampToValueAtTime(560, now + 0.34);
        leafFilt.Q.value = 0.85;
        const leafG = ctx.createGain();
        leafG.gain.setValueAtTime(0.001, now);
        leafG.gain.linearRampToValueAtTime(0.26 * vol, now + 0.04);
        leafG.gain.exponentialRampToValueAtTime(0.001, now + 0.35);
        leafSrc.connect(leafFilt);
        leafFilt.connect(leafG);
        leafG.connect(this.sfxGain);
        leafSrc.start(now + 0.015, Math.random() * 1.6, 0.35);
      }
      return;
    }

    // Rock shatter: sharp mineral fracture crack + seismic sub slam + tumbling rubble clatter
    const crackOsc = ctx.createOscillator();
    const crackG = ctx.createGain();
    crackOsc.type = 'triangle';
    crackOsc.frequency.setValueAtTime(410 / (0.8 + 0.25 * hNorm), now);
    crackOsc.frequency.exponentialRampToValueAtTime(88, now + 0.05);
    crackG.gain.setValueAtTime(0.34 * vol, now);
    crackG.gain.exponentialRampToValueAtTime(0.001, now + 0.058);
    crackOsc.connect(crackG);
    crackG.connect(this.sfxGain);
    crackOsc.start(now);
    crackOsc.stop(now + 0.065);

    const bassOsc = ctx.createOscillator();
    const bassLp = ctx.createBiquadFilter();
    const bassG = ctx.createGain();
    bassOsc.type = 'sawtooth';
    bassOsc.frequency.setValueAtTime(106 / (0.72 + 0.34 * hNorm), now);
    bassOsc.frequency.exponentialRampToValueAtTime(24, now + 0.30);
    bassLp.type = 'lowpass';
    bassLp.frequency.setValueAtTime(360, now);
    bassLp.frequency.exponentialRampToValueAtTime(110, now + 0.30);
    bassG.gain.setValueAtTime(0.46 * vol, now);
    bassG.gain.exponentialRampToValueAtTime(0.001, now + 0.33);
    bassOsc.connect(bassLp);
    bassLp.connect(bassG);
    bassG.connect(this.sfxGain);
    bassOsc.start(now);
    bassOsc.stop(now + 0.35);

    if (this.noiseBuffer) {
      // Main heavy stone shatter crumble
      const smashSrc = ctx.createBufferSource();
      smashSrc.buffer = this.noiseBuffer;
      const smashFilt = ctx.createBiquadFilter();
      smashFilt.type = 'lowpass';
      smashFilt.frequency.setValueAtTime(1350, now);
      smashFilt.frequency.exponentialRampToValueAtTime(210, now + 0.32);
      const smashG = ctx.createGain();
      smashG.gain.setValueAtTime(0.44 * vol, now);
      smashG.gain.exponentialRampToValueAtTime(0.001, now + 0.34);
      smashSrc.connect(smashFilt);
      smashFilt.connect(smashG);
      smashG.connect(this.sfxGain);
      smashSrc.start(now, Math.random() * 1.6, 0.35);

      // Staggered tumbling granite/gravel debris clatters
      const clatterOffsets = [0.005, 0.055, 0.115, 0.185];
      const clatterFreqs = [1850, 1280, 980, 1480];
      for (let i = 0; i < clatterOffsets.length; i++) {
        const t = now + clatterOffsets[i];
        const cSrc = ctx.createBufferSource();
        cSrc.buffer = this.noiseBuffer;
        const cFilt = ctx.createBiquadFilter();
        cFilt.type = 'bandpass';
        cFilt.frequency.setValueAtTime(clatterFreqs[i] * (0.9 + Math.random() * 0.22), t);
        cFilt.Q.value = 2.6;
        const cG = ctx.createGain();
        cG.gain.setValueAtTime((0.34 - i * 0.065) * vol, t);
        cG.gain.exponentialRampToValueAtTime(0.001, t + 0.065);
        cSrc.connect(cFilt);
        cFilt.connect(cG);
        cG.connect(this.sfxGain);
        cSrc.start(t, Math.random() * 1.8, 0.075);
      }
    }
  }

  public playBallCollision(
    impactSpeed: number,
    chipped: boolean,
    selfRadius: number,
    otherRadius: number,
  ): void {
    const ctx = this.readyForSfx();
    if (!ctx || !this.sfxGain) return;
    const perfNow = performance.now();
    if (!chipped && perfNow - this.lastBallColTime < 90) return;
    if (chipped && perfNow - this.lastBallColTime < 70) return;
    this.lastBallColTime = perfNow;

    const now = ctx.currentTime;
    const safeSpeed = Number.isFinite(impactSpeed) ? impactSpeed : 4;
    const safeSelfR = Number.isFinite(selfRadius) ? selfRadius : 1;
    const safeOtherR = Number.isFinite(otherRadius) ? otherRadius : 1;
    const intensity = Math.max(0.48, Math.min(1.15, safeSpeed / 9.5 + (chipped ? 0.32 : 0)));
    const avgRadius = (safeSelfR + safeOtherR) * 0.5;
    const pitchScale = Math.max(0.54, 1 / (1 + Math.max(0, avgRadius - 1) * 0.036));

    // 1. Deep weighted spherical core thud (felt low-end mass impact)
    const bodyOsc = ctx.createOscillator();
    const bodyG = ctx.createGain();
    bodyOsc.type = 'sine';
    bodyOsc.frequency.setValueAtTime(175 * pitchScale, now);
    bodyOsc.frequency.exponentialRampToValueAtTime(42 * pitchScale, now + 0.17);
    bodyG.gain.setValueAtTime(0.60 * intensity, now);
    bodyG.gain.exponentialRampToValueAtTime(0.001, now + 0.19);
    bodyOsc.connect(bodyG);
    bodyG.connect(this.sfxGain);
    bodyOsc.start(now);
    bodyOsc.stop(now + 0.20);

    // 2. Realistic solid shell knock (dual resonant sphere modes)
    const shellOsc = ctx.createOscillator();
    const shellG = ctx.createGain();
    shellOsc.type = 'triangle';
    shellOsc.frequency.setValueAtTime(275 * pitchScale, now);
    shellOsc.frequency.exponentialRampToValueAtTime(112 * pitchScale, now + 0.095);
    shellG.gain.setValueAtTime(0.30 * intensity, now);
    shellG.gain.exponentialRampToValueAtTime(0.001, now + 0.105);
    shellOsc.connect(shellG);
    shellG.connect(this.sfxGain);
    shellOsc.start(now);
    shellOsc.stop(now + 0.115);

    const clackOsc = ctx.createOscillator();
    const clackG = ctx.createGain();
    clackOsc.type = 'sine';
    clackOsc.frequency.setValueAtTime(480 * pitchScale, now);
    clackOsc.frequency.exponentialRampToValueAtTime(155 * pitchScale, now + 0.04);
    clackG.gain.setValueAtTime(0.24 * intensity, now);
    clackG.gain.exponentialRampToValueAtTime(0.001, now + 0.048);
    clackOsc.connect(clackG);
    clackG.connect(this.sfxGain);
    clackOsc.start(now);
    clackOsc.stop(now + 0.055);

    // 3. Sharp physical surface slap transient + mineral chip scrape
    if (this.noiseBuffer) {
      const slapSrc = ctx.createBufferSource();
      slapSrc.buffer = this.noiseBuffer;
      const slapFilt = ctx.createBiquadFilter();
      slapFilt.type = 'bandpass';
      slapFilt.frequency.setValueAtTime(Math.max(420, 920 * pitchScale), now);
      slapFilt.frequency.exponentialRampToValueAtTime(260, now + 0.05);
      slapFilt.Q.value = 1.4;
      const slapG = ctx.createGain();
      slapG.gain.setValueAtTime(0.45 * intensity, now);
      slapG.gain.exponentialRampToValueAtTime(0.001, now + 0.055);
      slapSrc.connect(slapFilt);
      slapFilt.connect(slapG);
      slapG.connect(this.sfxGain);
      slapSrc.start(now, Math.random() * 1.5, 0.065);

      if (chipped || impactSpeed > 6) {
        const chipSrc = ctx.createBufferSource();
        chipSrc.buffer = this.noiseBuffer;
        const chipFilt = ctx.createBiquadFilter();
        chipFilt.type = 'bandpass';
        chipFilt.frequency.setValueAtTime(1520, now + 0.008);
        chipFilt.frequency.exponentialRampToValueAtTime(380, now + 0.16);
        chipFilt.Q.value = 1.5;
        const chipG = ctx.createGain();
        chipG.gain.setValueAtTime((chipped ? 0.42 : 0.22) * intensity, now + 0.008);
        chipG.gain.exponentialRampToValueAtTime(0.001, now + 0.17);
        chipSrc.connect(chipFilt);
        chipFilt.connect(chipG);
        chipG.connect(this.sfxGain);
        chipSrc.start(now + 0.005, Math.random() * 1.5, 0.18);
      }
    }
  }

  public playBallAbsorb(selfRadius: number): void {
    const ctx = this.readyForSfx();
    if (!ctx || !this.sfxGain) return;
    const now = ctx.currentTime;
    const pitchScale = Math.max(0.65, 1 / (1 + Math.max(0, selfRadius - 1) * 0.025));

    // Deep resonant gulp sweep + triumphant chime
    const osc1 = ctx.createOscillator();
    const g1 = ctx.createGain();
    osc1.type = 'sine';
    osc1.frequency.setValueAtTime(160 * pitchScale, now);
    osc1.frequency.exponentialRampToValueAtTime(420 * pitchScale, now + 0.16);
    g1.gain.setValueAtTime(0.38, now);
    g1.gain.exponentialRampToValueAtTime(0.001, now + 0.24);
    osc1.connect(g1);
    g1.connect(this.sfxGain);
    osc1.start(now);
    osc1.stop(now + 0.25);

    const osc2 = ctx.createOscillator();
    const g2 = ctx.createGain();
    osc2.type = 'triangle';
    osc2.frequency.setValueAtTime(523.25 * pitchScale, now + 0.06);
    osc2.frequency.setValueAtTime(659.25 * pitchScale, now + 0.12);
    g2.gain.setValueAtTime(0.001, now);
    g2.gain.linearRampToValueAtTime(0.24, now + 0.08);
    g2.gain.exponentialRampToValueAtTime(0.001, now + 0.34);
    osc2.connect(g2);
    g2.connect(this.sfxGain);
    osc2.start(now + 0.05);
    osc2.stop(now + 0.35);
  }

  public playPlayerDefeated(): void {
    const ctx = this.readyForSfx();
    if (!ctx || !this.sfxGain) return;
    this.stopAndResetRolling();
    const now = ctx.currentTime;

    const osc = ctx.createOscillator();
    const lp = ctx.createBiquadFilter();
    const g = ctx.createGain();
    osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(240, now);
    osc.frequency.exponentialRampToValueAtTime(52, now + 0.42);
    lp.type = 'lowpass';
    lp.frequency.setValueAtTime(900, now);
    lp.frequency.exponentialRampToValueAtTime(160, now + 0.42);
    g.gain.setValueAtTime(0.34, now);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.46);
    osc.connect(lp);
    lp.connect(g);
    g.connect(this.sfxGain);
    osc.start(now);
    osc.stop(now + 0.48);
  }

  public playMeteorSpawn(attenuation: number): void {
    const ctx = this.readyForSfx();
    if (!ctx || !this.sfxGain || attenuation <= 0.05) return;
    const perfNow = performance.now();
    if (perfNow - this.lastMeteorSpawnTime < 220) return;
    this.lastMeteorSpawnTime = perfNow;

    const now = ctx.currentTime;
    const vol = Math.min(1, attenuation) * 0.24;
    if (this.noiseBuffer) {
      const nSrc = ctx.createBufferSource();
      nSrc.buffer = this.noiseBuffer;
      const filt = ctx.createBiquadFilter();
      filt.type = 'bandpass';
      filt.frequency.setValueAtTime(1400, now);
      filt.frequency.exponentialRampToValueAtTime(340, now + 1.1);
      filt.Q.value = 3.2;

      const ng = ctx.createGain();
      ng.gain.setValueAtTime(0.001, now);
      ng.gain.linearRampToValueAtTime(vol, now + 0.18);
      ng.gain.exponentialRampToValueAtTime(0.001, now + 1.15);

      nSrc.connect(filt);
      filt.connect(ng);
      ng.connect(this.sfxGain);
      nSrc.start(now, Math.random() * 1.2, 1.2);
    }
  }

  public playMeteorImpact(attenuation: number, hitSelf: boolean): void {
    const ctx = this.readyForSfx();
    if (!ctx || !this.sfxGain || (!hitSelf && attenuation <= 0.04)) return;
    const perfNow = performance.now();
    if (!hitSelf && perfNow - this.lastMeteorImpactTime < 120) return;
    this.lastMeteorImpactTime = perfNow;

    const now = ctx.currentTime;
    const vol = hitSelf ? 0.95 : Math.min(1, attenuation * 0.9);

    // Sub-bass explosion boom
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(115, now);
    osc.frequency.exponentialRampToValueAtTime(28, now + 0.55);
    g.gain.setValueAtTime(0.55 * vol, now);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.62);
    osc.connect(g);
    g.connect(this.sfxGain);
    osc.start(now);
    osc.stop(now + 0.64);

    // Explosion rumble burst
    if (this.noiseBuffer) {
      const nSrc = ctx.createBufferSource();
      nSrc.buffer = this.noiseBuffer;
      const filt = ctx.createBiquadFilter();
      filt.type = 'lowpass';
      filt.frequency.setValueAtTime(1100, now);
      filt.frequency.exponentialRampToValueAtTime(140, now + 0.72);
      const ng = ctx.createGain();
      ng.gain.setValueAtTime(0.45 * vol, now);
      ng.gain.exponentialRampToValueAtTime(0.001, now + 0.76);
      nSrc.connect(filt);
      filt.connect(ng);
      ng.connect(this.sfxGain);
      nSrc.start(now, Math.random() * 1.5, 0.78);
    }
  }

  public playGrowthMilestone(): void {
    const ctx = this.readyForSfx();
    if (!ctx || !this.sfxGain) return;
    const now = ctx.currentTime;
    const notes = [392.0, 523.25, 659.25];
    for (let i = 0; i < notes.length; i++) {
      const t = now + i * 0.065;
      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(notes[i], t);
      g.gain.setValueAtTime(0.001, t);
      g.gain.linearRampToValueAtTime(0.115, t + 0.02);
      g.gain.exponentialRampToValueAtTime(0.001, t + 0.28);
      osc.connect(g);
      g.connect(this.sfxGain);
      osc.start(t);
      osc.stop(t + 0.3);
    }
  }

  public playVictoryFanfare(): void {
    this.stopAndResetRolling();
    const ctx = this.readyForSfx();
    if (!ctx || !this.sfxGain) return;
    const now = ctx.currentTime;

    // Uplifting triumphant major arpeggio + warm harmonic chord
    const notes: [number, number, number][] = [
      [523.25, 0.0, 0.22],
      [659.25, 0.09, 0.22],
      [783.99, 0.18, 0.24],
      [1046.5, 0.28, 0.52],
      [783.99, 0.44, 0.26],
      [1046.5, 0.56, 0.85],
    ];
    for (const [freq, offset, dur] of notes) {
      const t = now + offset;
      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(freq, t);
      g.gain.setValueAtTime(0.001, t);
      g.gain.linearRampToValueAtTime(0.22, t + 0.02);
      g.gain.exponentialRampToValueAtTime(0.001, t + dur);
      osc.connect(g);
      g.connect(this.sfxGain);
      osc.start(t);
      osc.stop(t + dur + 0.02);
    }

    const shimmer = ctx.createOscillator();
    const shimmerG = ctx.createGain();
    shimmer.type = 'sine';
    shimmer.frequency.setValueAtTime(1567.98, now + 0.56);
    shimmerG.gain.setValueAtTime(0.001, now + 0.56);
    shimmerG.gain.linearRampToValueAtTime(0.11, now + 0.62);
    shimmerG.gain.exponentialRampToValueAtTime(0.001, now + 1.45);
    shimmer.connect(shimmerG);
    shimmerG.connect(this.sfxGain);
    shimmer.start(now + 0.56);
    shimmer.stop(now + 1.48);
  }

  public playWorldReset(): void {
    this.stopAndResetRolling();
    const ctx = this.readyForSfx();
    if (!ctx || !this.sfxGain) return;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(260, now);
    osc.frequency.exponentialRampToValueAtTime(420, now + 0.16);
    g.gain.setValueAtTime(0.001, now);
    g.gain.linearRampToValueAtTime(0.14, now + 0.02);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.22);
    osc.connect(g);
    g.connect(this.sfxGain);
    osc.start(now);
    osc.stop(now + 0.24);
  }

  public dispose(): void {
    this.disposed = true;
    if (typeof window !== 'undefined') {
      window.removeEventListener('pointerdown', this.handleUnlockGesture, { capture: true });
      window.removeEventListener('touchstart', this.handleUnlockGesture, { capture: true });
      window.removeEventListener('keydown', this.handleUnlockGesture, { capture: true });
      window.removeEventListener('click', this.handleUnlockGesture, { capture: true });
      document.removeEventListener('visibilitychange', this.handleVisibilityChange);
    }
    this.stopAndResetRolling();
    try {
      this.ambientSource?.stop();
      this.ambientSource?.disconnect();
    } catch {
      // Ignore
    }
    try {
      this.rainSource?.stop();
      this.rainSource?.disconnect();
    } catch {
      // Ignore
    }
    try {
      this.musicGain?.disconnect();
      this.sfxGain?.disconnect();
      this.sfxCompressor?.disconnect();
      this.rollingFilter?.disconnect();
      this.rollingGain?.disconnect();
      this.rainGain?.disconnect();
    } catch {
      // Ignore
    }
    this.ambientSource = null;
    this.rainSource = null;
    this.musicGain = null;
    this.sfxGain = null;
    this.sfxCompressor = null;
    this.rollingFilter = null;
    this.rollingGain = null;
    this.rainGain = null;
    if (this.ctx) {
      void this.ctx.close().catch(() => {});
      this.ctx = null;
    }
  }
}
