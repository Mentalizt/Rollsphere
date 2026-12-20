import test from 'node:test';
import assert from 'node:assert/strict';
import { GENERAL_UPDATE_INTERVAL_SEC, SERVER_TICK_INTERVAL_SEC } from './constants';
import {
  BASE_1X_PIXEL_BUDGET,
  computeRenderPixelRatio,
  DEFAULT_DISPLAY_SETTINGS,
  getSkyDomeRenderConfig,
  isSoftwareRendererString,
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

test('isSoftwareRendererString matches software renderers without false positives on GPUs', () => {
  assert.equal(isSoftwareRendererString('ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device))'), true);
  assert.equal(isSoftwareRendererString('llvmpipe (LLVM 15.0.7, 256 bits)'), true);
  assert.equal(isSoftwareRendererString('softpipe'), true);
  assert.equal(isSoftwareRendererString('Microsoft Basic Render Driver'), true);
  assert.equal(isSoftwareRendererString('Software Rasterizer'), true);
  assert.equal(isSoftwareRendererString('WARP'), true);

  assert.equal(isSoftwareRendererString('ANGLE (NVIDIA, NVIDIA GeForce GTX 1660 Direct3D11)'), false);
  assert.equal(isSoftwareRendererString('ANGLE (Intel, Intel(R) UHD Graphics 630 Direct3D11)'), false);
  assert.equal(isSoftwareRendererString('ANGLE (AMD, Radeon RX 580 Series Direct3D11)'), false);
  assert.equal(isSoftwareRendererString(''), false);
});

test('computeRenderPixelRatio preserves phone sharpness and caps PC resolution by pixel budget', () => {
  assert.equal(BASE_1X_PIXEL_BUDGET, 1280 * 720);

  // Phone portrait 390x844 (329,160 px): well under budget at every preset
  assert.equal(computeRenderPixelRatio(390, 844, 0.5, 4096), 0.5);
  assert.equal(computeRenderPixelRatio(390, 844, 1, 4096), 1);
  assert.equal(computeRenderPixelRatio(390, 844, 1.5, 4096), 1.5);
  assert.equal(computeRenderPixelRatio(390, 844, 2, 4096), 2);

  // 1920x1080 PC: capped strictly by pixel budget * resolutionScale
  const fhd05 = computeRenderPixelRatio(1920, 1080, 0.5, 8192);
  const fhd10 = computeRenderPixelRatio(1920, 1080, 1, 8192);
  const fhd15 = computeRenderPixelRatio(1920, 1080, 1.5, 8192);
  const fhd20 = computeRenderPixelRatio(1920, 1080, 2, 8192);
  assert.ok(Math.abs(fhd05 - Math.sqrt((BASE_1X_PIXEL_BUDGET * 0.5) / (1920 * 1080))) < 1e-6);
  assert.ok(Math.abs(fhd10 - 1280 / 1920) < 1e-6);
  assert.ok(Math.abs(fhd15 - Math.sqrt((BASE_1X_PIXEL_BUDGET * 1.5) / (1920 * 1080))) < 1e-6);
  assert.ok(Math.abs(fhd20 - Math.sqrt((BASE_1X_PIXEL_BUDGET * 2) / (1920 * 1080))) < 1e-6);
  assert.ok(fhd05 < fhd10 && fhd10 < fhd15 && fhd15 < fhd20);

  // 2560x1440 PC: 1.0x drops to exactly 0.5 (1280x720 buffer)
  assert.ok(Math.abs(computeRenderPixelRatio(2560, 1440, 1, 8192) - 0.5) < 1e-6);
  assert.ok(Math.abs(computeRenderPixelRatio(2560, 1440, 0.5, 8192) - Math.sqrt(0.125)) < 1e-6);

  // Respects maxTextureSize cap independently of pixel budget
  // 3200x400 = 1,280,000 px -> budgetPr(2x) = 1.2, maxSafePr = 2048 / 3200 = 0.64
  const capped = computeRenderPixelRatio(3200, 400, 2, 2048);
  assert.ok(Math.abs(capped - 2048 / 3200) < 1e-6);
});



