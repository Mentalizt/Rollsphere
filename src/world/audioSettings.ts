import { BALL_RADIUS_UNITS, PLANET_BASE_RADIUS } from './constants.ts';
import type { Vec3 } from './terrainMath.ts';

export interface AudioSettings {
  musicVolume: number; // 0..1
  soundVolume: number; // 0..1
}

export const AUDIO_SETTINGS_STORAGE_KEY = 'rollsphere_audio_settings_v1';

export const DEFAULT_AUDIO_SETTINGS: AudioSettings = {
  musicVolume: 0.65,
  soundVolume: 0.85,
};

function clamp01(value: number, fallback: number): number {
  if (!Number.isFinite(value)) return fallback;
  return Math.max(0, Math.min(1, value));
}

export function sanitizeAudioSettings(
  input: Partial<AudioSettings> | null | undefined,
): AudioSettings {
  const src = input ?? {};
  return {
    musicVolume: clamp01(
      src.musicVolume === undefined ? DEFAULT_AUDIO_SETTINGS.musicVolume : Number(src.musicVolume),
      DEFAULT_AUDIO_SETTINGS.musicVolume,
    ),
    soundVolume: clamp01(
      src.soundVolume === undefined ? DEFAULT_AUDIO_SETTINGS.soundVolume : Number(src.soundVolume),
      DEFAULT_AUDIO_SETTINGS.soundVolume,
    ),
  };
}

export function loadAudioSettings(): AudioSettings {
  try {
    if (typeof window !== 'undefined' && window.localStorage) {
      const raw = window.localStorage.getItem(AUDIO_SETTINGS_STORAGE_KEY);
      if (raw) {
        return sanitizeAudioSettings(JSON.parse(raw) as Partial<AudioSettings>);
      }
    }
  } catch {
    // Ignore storage/parse errors
  }
  return { ...DEFAULT_AUDIO_SETTINGS };
}

export function saveAudioSettings(settings: AudioSettings): AudioSettings {
  const clean = sanitizeAudioSettings(settings);
  try {
    if (typeof window !== 'undefined' && window.localStorage) {
      window.localStorage.setItem(AUDIO_SETTINGS_STORAGE_KEY, JSON.stringify(clean));
    }
  } catch {
    // Ignore storage quota/privacy errors
  }
  return clean;
}

export interface RollingAudioParams {
  shouldStart: boolean;
  shouldStop: boolean;
  gain: number;
  playbackRate: number;
  lowpassHz: number;
}

export const ROLLING_START_SPEED_THRESHOLD = 0.34;
export const ROLLING_STOP_SPEED_THRESHOLD = 0.22;

/**
 * Computes rolling loop state, gain, playback rate, and filter frequency
 * from current ball speed, grounded state, and ball radius.
 */
export function computeRollingAudioParams(
  speed: number,
  grounded: boolean,
  ballRadius: number,
  currentlyPlaying: boolean,
  airborneSec: number,
  paused: boolean,
): RollingAudioParams {
  if (paused || !Number.isFinite(speed)) {
    return {
      shouldStart: false,
      shouldStop: currentlyPlaying,
      gain: 0,
      playbackRate: 1.0,
      lowpassHz: 2200,
    };
  }

  const effectiveAirborneStop = !grounded && airborneSec > 0.14;
  if (effectiveAirborneStop || speed <= ROLLING_STOP_SPEED_THRESHOLD) {
    return {
      shouldStart: false,
      shouldStop: currentlyPlaying,
      gain: 0,
      playbackRate: 1.0,
      lowpassHz: 1400,
    };
  }

  const shouldStart = !currentlyPlaying && grounded && speed >= ROLLING_START_SPEED_THRESHOLD;
  const active = currentlyPlaying || shouldStart;
  if (!active) {
    return {
      shouldStart: false,
      shouldStop: false,
      gain: 0,
      playbackRate: 1.0,
      lowpassHz: 1800,
    };
  }

  const speedNorm = Math.min(1, Math.max(0, (speed - ROLLING_STOP_SPEED_THRESHOLD) / 14.0));
  const speedHigh = Math.min(1.35, speed / 18.0);
  const growth = Math.max(0, ballRadius - BALL_RADIUS_UNITS);
  const sizePitchScale = Math.max(0.62, 1 / (1 + growth * 0.04));

  const airborneDuck = grounded ? 1.0 : Math.max(0.15, 1.0 - airborneSec * 5.0);
  const gain = (0.14 + Math.pow(speedNorm, 0.72) * 0.62) * airborneDuck;
  const playbackRate = Math.max(
    0.58,
    Math.min(1.42, (0.76 + speedHigh * 0.42) * sizePitchScale),
  );
  const lowpassHz = Math.max(
    650,
    Math.min(7200, (1100 + speedNorm * 4400) * (0.65 + 0.35 * sizePitchScale)),
  );

  return {
    shouldStart,
    shouldStop: false,
    gain,
    playbackRate,
    lowpassHz,
  };
}

/**
 * Computes smooth spherical distance attenuation (0..1) between two unit directions on the planet.
 */
export function computeSphericalAudioAttenuation(
  listenerDir: Vec3,
  sourceDir: Vec3,
  maxDistanceUnits: number,
): number {
  if (maxDistanceUnits <= 0) return 0;
  const dot = Math.max(
    -1,
    Math.min(1, listenerDir.x * sourceDir.x + listenerDir.y * sourceDir.y + listenerDir.z * sourceDir.z),
  );
  const arcDist = Math.acos(dot) * PLANET_BASE_RADIUS;
  if (arcDist >= maxDistanceUnits) return 0;
  const t = 1 - arcDist / maxDistanceUnits;
  return t * t;
}

/**
 * Finds trimmed start/end timestamps (in seconds) to strip MP3 encoder padding silence
 * for truly seamless buffer looping.
 */
export function findTrimmedLoopBounds(
  samples: Float32Array,
  sampleRate: number,
  threshold = 0.0012,
  maxTrimSec = 0.08,
): { loopStart: number; loopEnd: number } {
  const duration = sampleRate > 0 ? samples.length / sampleRate : 0;
  if (samples.length === 0 || sampleRate <= 0 || duration < 0.35) {
    return { loopStart: 0, loopEnd: Math.max(0, duration) };
  }
  const maxTrimSamples = Math.min(Math.floor(samples.length * 0.2), Math.floor(maxTrimSec * sampleRate));

  let startIdx = 0;
  while (startIdx < maxTrimSamples && Math.abs(samples[startIdx]) < threshold) {
    startIdx++;
  }

  let endIdx = samples.length - 1;
  const minEndIdx = Math.max(startIdx + Math.floor(sampleRate * 0.25), samples.length - 1 - maxTrimSamples);
  while (endIdx > minEndIdx && Math.abs(samples[endIdx]) < threshold) {
    endIdx--;
  }

  const loopStart = startIdx / sampleRate;
  const loopEnd = (endIdx + 1) / sampleRate;
  if (loopEnd - loopStart < 0.25) {
    return { loopStart: 0, loopEnd: duration };
  }
  return { loopStart, loopEnd };
}
