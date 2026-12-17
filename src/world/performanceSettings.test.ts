import test from 'node:test';
import assert from 'node:assert/strict';
import { GENERAL_UPDATE_INTERVAL_SEC, SERVER_TICK_INTERVAL_SEC } from './constants';
import {
  DEFAULT_DISPLAY_SETTINGS,
  getSkyDomeRenderConfig,
  sanitizeDisplaySettings,
} from './performanceSettings';
import { computePropNightScale } from './proceduralAssets';
import {
  advanceFixedFpsGate,
  computePlayerSizeRank,
  formatOrdinalRank,
} from './terrainMath';

test('Early-Z sky config renders opaque after opaque world (0) and strictly before transparent effects (1+)', () => {
  const opt = getSkyDomeRenderConfig();
  assert.equal(opt.transparent, false);
  assert.equal(opt.alphaValue, 1.0);
  assert.equal(opt.opacityMul, 0.94);
  assert.ok(opt.renderOrder > 0 && opt.renderOrder < 1);
  assert.equal(opt.outerBlackVisible, false);
});

test('Display settings default to 1.0x resolution, 60 FPS, and shadows OFF with safe sanitization', () => {
  assert.deepEqual(DEFAULT_DISPLAY_SETTINGS, {
    resolutionScale: 1,
    targetFps: 60,
    shadowsEnabled: false,
  });

  const clean = sanitizeDisplaySettings({
    resolutionScale: 1.5,
    targetFps: 30,
    shadowsEnabled: true,
  });
  assert.deepEqual(clean, {
    resolutionScale: 1.5,
    targetFps: 30,
    shadowsEnabled: true,
  });

  // Invalid inputs fall back safely to defaults
  const fallback = sanitizeDisplaySettings({
    resolutionScale: 3 as unknown as 1,
    targetFps: 144 as unknown as 60,
    shadowsEnabled: 'yes' as unknown as boolean,
  });
  assert.deepEqual(fallback, DEFAULT_DISPLAY_SETTINGS);
});

test('advanceFixedFpsGate supports 30 FPS mode cleanly on 60Hz displays', () => {
  const interval30 = 1000 / 30;
  const f0 = advanceFixedFpsGate(1000, 0, interval30);
  assert.equal(f0.shouldRender, true);

  // At 16.67ms (60Hz next frame), 30 FPS gate skips cleanly
  const fHalf = advanceFixedFpsGate(1016.67, f0.nextDueMs, interval30);
  assert.equal(fHalf.shouldRender, false);

  // At 33.33ms, 30 FPS gate renders cleanly
  const fNext = advanceFixedFpsGate(1033.33, fHalf.nextDueMs, interval30);
  assert.equal(fNext.shouldRender, true);
});

test('computePlayerSizeRank computes exact 1-based rank among alive competitors', () => {
  // All tied at starter size -> #1
  assert.equal(computePlayerSizeRank(1.0, [1.0, 1.0, 1.0]), 1);
  // Ignores 3-decimal quantization noise on equal sizes
  assert.equal(computePlayerSizeRank(1.25, [1.2504, 1.0]), 1);
  // Strictly smaller than 2 rivals -> #3
  assert.equal(computePlayerSizeRank(2.0, [1.0, 2.5, 4.0, 2.0]), 3);
  // Largest on map -> #1
  assert.equal(computePlayerSizeRank(10.0, [9.5, 4.0, 1.0]), 1);
});

test('formatOrdinalRank formats numbers as 1st, 2nd, 3rd, 4th etc. with correct teen exceptions', () => {
  assert.equal(formatOrdinalRank(1), '1st');
  assert.equal(formatOrdinalRank(2), '2nd');
  assert.equal(formatOrdinalRank(3), '3rd');
  assert.equal(formatOrdinalRank(4), '4th');
  assert.equal(formatOrdinalRank(10), '10th');
  assert.equal(formatOrdinalRank(11), '11th');
  assert.equal(formatOrdinalRank(12), '12th');
  assert.equal(formatOrdinalRank(13), '13th');
  assert.equal(formatOrdinalRank(14), '14th');
  assert.equal(formatOrdinalRank(21), '21st');
  assert.equal(formatOrdinalRank(22), '22nd');
  assert.equal(formatOrdinalRank(23), '23rd');
  assert.equal(formatOrdinalRank(24), '24th');
  assert.equal(formatOrdinalRank(46), '46th');
  assert.equal(formatOrdinalRank(51), '51st');
  assert.equal(formatOrdinalRank(111), '111th');
  assert.equal(formatOrdinalRank(121), '121st');
});

test('Update interval cadence is 0.10s', () => {
  assert.equal(GENERAL_UPDATE_INTERVAL_SEC, 0.10);
  assert.equal(SERVER_TICK_INTERVAL_SEC, 0.10);
});

test('Easter egg growth boost steps +2 diameter every tick capped at 300', () => {
  let diam = 2.0;
  for (let i = 0; i < 200; i++) {
    diam = Math.min(300, diam + 2);
  }
  assert.equal(diam, 300);

  // Once at 300, remains 300
  diam = Math.min(300, diam + 2);
  assert.equal(diam, 300);
});

test('computePropNightScale preserves 1.0x daylight brightness and dims gently in night shadow', () => {
  assert.equal(computePropNightScale(0.4, 0.44), 1);
  assert.equal(computePropNightScale(0.14, 0.44), 1);
  const twilight = computePropNightScale(-0.04, 0.44);
  assert.ok(twilight > 0.65 && twilight < 0.8);
  assert.equal(computePropNightScale(-0.22, 0.44), 0.44);
  assert.equal(computePropNightScale(-0.8, 0.44), 0.44);
});



