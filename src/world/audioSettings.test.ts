import assert from 'node:assert/strict';
import test from 'node:test';
import {
  computeRollingAudioParams,
  computeSphericalAudioAttenuation,
  DEFAULT_AUDIO_SETTINGS,
  findTrimmedLoopBounds,
  sanitizeAudioSettings,
} from './audioSettings';

test('Audio settings default to 0.65 music and 0.85 sound with safe clamping', () => {
  const def = sanitizeAudioSettings(undefined);
  assert.equal(def.musicVolume, DEFAULT_AUDIO_SETTINGS.musicVolume);
  assert.equal(def.soundVolume, DEFAULT_AUDIO_SETTINGS.soundVolume);

  const clamped = sanitizeAudioSettings({ musicVolume: 2.5, soundVolume: -0.4 });
  assert.equal(clamped.musicVolume, 1);
  assert.equal(clamped.soundVolume, 0);

  const invalid = sanitizeAudioSettings({ musicVolume: Number.NaN, soundVolume: Number.POSITIVE_INFINITY });
  assert.equal(invalid.musicVolume, DEFAULT_AUDIO_SETTINGS.musicVolume);
  assert.equal(invalid.soundVolume, DEFAULT_AUDIO_SETTINGS.soundVolume);
});

test('computeRollingAudioParams starts from moving threshold, adapts to speed/size, and stops/resets at rest', () => {
  // At rest: never starts
  const idle = computeRollingAudioParams(0.1, true, 1, false, 0, false);
  assert.equal(idle.shouldStart, false);
  assert.equal(idle.shouldStop, false);
  assert.equal(idle.gain, 0);

  // Moving above start threshold: triggers start from beginning
  const start = computeRollingAudioParams(2.5, true, 1, false, 0, false);
  assert.equal(start.shouldStart, true);
  assert.equal(start.shouldStop, false);
  assert.ok(start.gain > 0.15);

  // Faster speed produces higher gain & higher playbackRate
  const cruise = computeRollingAudioParams(10, true, 1, true, 0, false);
  const fast = computeRollingAudioParams(18, true, 1, true, 0, false);
  assert.ok(fast.gain > cruise.gain);
  assert.ok(fast.playbackRate > cruise.playbackRate);

  // Giant ball rolls deeper (lower playbackRate) at same speed
  const giant = computeRollingAudioParams(18, true, 30, true, 0, false);
  assert.ok(giant.playbackRate < fast.playbackRate);

  // Stopping below stop threshold stops & resets loop so next move starts from beginning
  const stopped = computeRollingAudioParams(0.15, true, 1, true, 0, false);
  assert.equal(stopped.shouldStop, true);
  assert.equal(stopped.gain, 0);

  // Pausing also stops & resets rolling loop
  const paused = computeRollingAudioParams(12, true, 1, true, 0, true);
  assert.equal(paused.shouldStop, true);
  assert.equal(paused.gain, 0);
});

test('computeSphericalAudioAttenuation falls off smoothly across planet distance', () => {
  const here = { x: 0, y: 0, z: 1 };
  const exact = computeSphericalAudioAttenuation(here, here, 200);
  assert.equal(exact, 1);

  const mid = computeSphericalAudioAttenuation(here, { x: 0.12, y: 0, z: Math.sqrt(1 - 0.12 * 0.12) }, 200);
  assert.ok(mid > 0.2 && mid < 0.8);

  const far = computeSphericalAudioAttenuation(here, { x: 0, y: 0, z: -1 }, 200);
  assert.equal(far, 0);
});

test('findTrimmedLoopBounds strips leading/trailing encoder padding silence safely', () => {
  const sr = 1000;
  const buf = new Float32Array(1000); // 1 second
  for (let i = 25; i < 960; i++) {
    buf[i] = 0.25;
  }
  const { loopStart, loopEnd } = findTrimmedLoopBounds(buf, sr);
  assert.ok(Math.abs(loopStart - 0.025) < 1e-6);
  assert.ok(Math.abs(loopEnd - 0.96) < 1e-6);
});
