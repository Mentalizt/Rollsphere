import test from 'node:test';
import assert from 'node:assert/strict';
import {
  computeEffectiveShadowState,
  computeShadowCameraParams,
  DEFAULT_SHADOW_SETTINGS,
  sanitizeShadowSettings,
} from './shadowSettings';

test('shadow settings sanitize invalid/extreme numbers and preserve valid ranges', () => {
  const dirty = sanitizeShadowSettings({
    mapSize: 99999,
    radius: -5,
    bias: 0.5,
    normalBias: -1,
    contactOpacity: 2.4,
    intensity: -0.2,
    frustumScale: 10,
    camNear: 300,
    camFar: 100, // lower than near -> clamped >= near + 20
    lightDist: 10,
    lodPlantsDiam: 120,
    lodPropsDiam: 80, // ordered >= lodPlantsDiam
    lodAllDiam: 90,   // ordered >= lodPropsDiam
    blurSamples: 99,
    mapType: 'vsm',
  });

  assert.equal(dirty.mapSize, 4096);
  assert.equal(dirty.radius, 0);
  assert.equal(dirty.bias, 0.005);
  assert.equal(dirty.normalBias, 0);
  assert.equal(dirty.contactOpacity, 1);
  assert.equal(dirty.intensity, 0);
  assert.equal(dirty.frustumScale, 2.5);
  assert.equal(dirty.camNear, 300);
  assert.equal(dirty.camFar, 320);
  assert.equal(dirty.lightDist, 50);
  assert.equal(dirty.lodPlantsDiam, 120);
  assert.equal(dirty.lodPropsDiam, 120);
  assert.equal(dirty.lodAllDiam, 120);
  assert.equal(dirty.blurSamples, 25);
  assert.equal(dirty.mapType, 'vsm');
});

test('effective shadow state respects master toggle, per-layer switches, and custom LOD thresholds', () => {
  const allOff = computeEffectiveShadowState(
    4,
    sanitizeShadowSettings({ ...DEFAULT_SHADOW_SETTINGS, enabled: false }),
  );
  assert.equal(DEFAULT_SHADOW_SETTINGS.enabled, false);
  assert.equal(allOff.anyCastShadow, false);
  assert.equal(allOff.planetReceive, false);
  assert.equal(allOff.contactSelf, false);
  assert.equal(allOff.tierIndex, 3);

  const customLod = sanitizeShadowSettings({
    ...DEFAULT_SHADOW_SETTINGS,
    enabled: true,
    lodPlantsDiam: 10,
    lodPropsDiam: 20,
    lodAllDiam: 30,
  });
  const at12 = computeEffectiveShadowState(12, customLod);
  assert.equal(at12.tierIndex, 1);
  assert.equal(at12.plants, false);
  assert.equal(at12.props, true);
  assert.equal(at12.selfBall, true);

  const at25 = computeEffectiveShadowState(25, customLod);
  assert.equal(at25.tierIndex, 2);
  assert.equal(at25.props, false);
  assert.equal(at25.otherBalls, false);
  assert.equal(at25.selfBall, true);

  const noDynamicLod = sanitizeShadowSettings({
    ...customLod,
    dynamicLod: false,
    plants: false,
  });
  const at500 = computeEffectiveShadowState(500, noDynamicLod);
  assert.equal(at500.tierIndex, 0);
  assert.equal(at500.plants, false);
  assert.equal(at500.props, true);
  assert.equal(at500.selfBall, true);
});

test('shadow camera params scale frustum half-extent and respect near/far/lightDist', () => {
  const tighter = sanitizeShadowSettings({
    ...DEFAULT_SHADOW_SETTINGS,
    frustumScale: 0.5,
    camNear: 20,
    camFar: 640,
    lightDist: 300,
  });
  const params = computeShadowCameraParams(2, tighter);
  assert.equal(params.frustumHalf, 46);
  assert.equal(params.lightDist, 300);
  assert.equal(params.near, 20);
  assert.equal(params.far, 640);

  const defParams = computeShadowCameraParams(1, DEFAULT_SHADOW_SETTINGS);
  assert.equal(DEFAULT_SHADOW_SETTINGS.texelSnap, false);
  assert.equal(DEFAULT_SHADOW_SETTINGS.radius, 3);
  assert.equal(DEFAULT_SHADOW_SETTINGS.bias, 0.002);
  assert.equal(DEFAULT_SHADOW_SETTINGS.normalBias, 0.02);
  assert.equal(DEFAULT_SHADOW_SETTINGS.contactOpacity, 0.38);
  assert.equal(DEFAULT_SHADOW_SETTINGS.frustumScale, 1.25);
  assert.equal(defParams.frustumHalf, 115);
});
