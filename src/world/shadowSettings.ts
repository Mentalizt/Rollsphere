import { SHADOW_MAP_SIZE } from './constants.ts';
import { getShadowQualityTier, selectShadowTierHalfExtent } from './terrainMath.ts';

export type ShadowMapFilterType = 'basic' | 'pcf' | 'vsm';

export interface ShadowSettings {
  // Toggles
  enabled: boolean;
  planetReceive: boolean;
  selfBall: boolean;
  otherBalls: boolean;
  props: boolean;
  plants: boolean;
  contactEnabled: boolean;
  texelSnap: boolean;
  dynamicLod: boolean;
  autoUpdate: boolean;

  // Filter Type
  mapType: ShadowMapFilterType;

  // Continuous Sliders
  intensity: number;
  radius: number;
  blurSamples: number;
  bias: number;
  normalBias: number;
  contactOpacity: number;
  frustumScale: number;

  // Numeric Inputs
  mapSize: number;
  camNear: number;
  camFar: number;
  lightDist: number;
  lodPlantsDiam: number;
  lodPropsDiam: number;
  lodAllDiam: number;
}

export const SHADOW_SETTINGS_STORAGE_KEY = 'rollsphere_shadow_settings_v1';

export const DEFAULT_SHADOW_SETTINGS: ShadowSettings = {
  enabled: false,
  planetReceive: true,
  selfBall: true,
  otherBalls: true,
  props: true,
  plants: true,
  contactEnabled: true,
  texelSnap: false,
  dynamicLod: true,
  autoUpdate: true,

  mapType: 'pcf',

  intensity: 1.0,
  radius: 3.0,
  blurSamples: 8,
  bias: 0.002,
  normalBias: 0.02,
  contactOpacity: 0.38,
  frustumScale: 1.25,

  mapSize: SHADOW_MAP_SIZE,
  camNear: 60,
  camFar: 520,
  lightDist: 240,
  lodPlantsDiam: 50,
  lodPropsDiam: 150,
  lodAllDiam: 250,
};

function clampNum(v: unknown, fallback: number, min: number, max: number): number {
  const n = typeof v === 'number' ? v : Number(v);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, n));
}

function clampInt(v: unknown, fallback: number, min: number, max: number): number {
  return Math.round(clampNum(v, fallback, min, max));
}

function boolVal(v: unknown, fallback: boolean): boolean {
  return typeof v === 'boolean' ? v : fallback;
}

export function sanitizeShadowSettings(
  input: Partial<ShadowSettings> | null | undefined,
): ShadowSettings {
  const src = input ?? {};
  const d = DEFAULT_SHADOW_SETTINGS;

  const mapType: ShadowMapFilterType =
    src.mapType === 'basic' || src.mapType === 'pcf' || src.mapType === 'vsm'
      ? src.mapType
      : d.mapType;

  const camNear = clampInt(src.camNear, d.camNear, 1, 500);
  const camFar = Math.max(camNear + 20, clampInt(src.camFar, d.camFar, 50, 3000));

  const lodPlantsDiam = clampInt(src.lodPlantsDiam, d.lodPlantsDiam, 0, 2000);
  const lodPropsDiam = Math.max(
    lodPlantsDiam,
    clampInt(src.lodPropsDiam, d.lodPropsDiam, 0, 2000),
  );
  const lodAllDiam = Math.max(
    lodPropsDiam,
    clampInt(src.lodAllDiam, d.lodAllDiam, 0, 2000),
  );

  return {
    enabled: boolVal(src.enabled, d.enabled),
    planetReceive: boolVal(src.planetReceive, d.planetReceive),
    selfBall: boolVal(src.selfBall, d.selfBall),
    otherBalls: boolVal(src.otherBalls, d.otherBalls),
    props: boolVal(src.props, d.props),
    plants: boolVal(src.plants, d.plants),
    contactEnabled: boolVal(src.contactEnabled, d.contactEnabled),
    texelSnap: boolVal(src.texelSnap, d.texelSnap),
    dynamicLod: boolVal(src.dynamicLod, d.dynamicLod),
    autoUpdate: boolVal(src.autoUpdate, d.autoUpdate),

    mapType,

    intensity: Number(clampNum(src.intensity, d.intensity, 0, 1).toFixed(2)),
    radius: Number(clampNum(src.radius, d.radius, 0, 6).toFixed(2)),
    blurSamples: clampInt(src.blurSamples, d.blurSamples, 2, 25),
    bias: Number(clampNum(src.bias, d.bias, -0.01, 0.005).toFixed(5)),
    normalBias: Number(clampNum(src.normalBias, d.normalBias, 0, 0.2).toFixed(4)),
    contactOpacity: Number(clampNum(src.contactOpacity, d.contactOpacity, 0, 1).toFixed(2)),
    frustumScale: Number(clampNum(src.frustumScale, d.frustumScale, 0.4, 2.5).toFixed(2)),

    mapSize: clampInt(src.mapSize, d.mapSize, 64, 4096),
    camNear,
    camFar,
    lightDist: clampInt(src.lightDist, d.lightDist, 50, 2000),
    lodPlantsDiam,
    lodPropsDiam,
    lodAllDiam,
  };
}

export interface EffectiveShadowState {
  tierIndex: 0 | 1 | 2 | 3;
  anyCastShadow: boolean;
  planetReceive: boolean;
  selfBall: boolean;
  otherBalls: boolean;
  props: boolean;
  plants: boolean;
  contactSelf: boolean;
  contactOtherBalls: boolean;
}

export function computeEffectiveShadowState(
  ballDiameter: number,
  settings: ShadowSettings,
): EffectiveShadowState {
  let lodTier: { tierIndex: 0 | 1 | 2 | 3; plants: boolean; propsAndOtherBalls: boolean; selfBall: boolean };
  if (!settings.dynamicLod) {
    lodTier = { tierIndex: 0, plants: true, propsAndOtherBalls: true, selfBall: true };
  } else if (
    settings.lodPlantsDiam === 50 &&
    settings.lodPropsDiam === 150 &&
    settings.lodAllDiam === 250
  ) {
    lodTier = getShadowQualityTier(ballDiameter);
  } else if (ballDiameter >= settings.lodAllDiam) {
    lodTier = { tierIndex: 3, plants: false, propsAndOtherBalls: false, selfBall: false };
  } else if (ballDiameter >= settings.lodPropsDiam) {
    lodTier = { tierIndex: 2, plants: false, propsAndOtherBalls: false, selfBall: true };
  } else if (ballDiameter >= settings.lodPlantsDiam) {
    lodTier = { tierIndex: 1, plants: false, propsAndOtherBalls: true, selfBall: true };
  } else {
    lodTier = { tierIndex: 0, plants: true, propsAndOtherBalls: true, selfBall: true };
  }

  const master = settings.enabled;
  const selfBall = master && settings.selfBall && lodTier.selfBall;
  const otherBalls = master && settings.otherBalls && lodTier.propsAndOtherBalls;
  const props = master && settings.props && lodTier.propsAndOtherBalls;
  const plants = master && settings.plants && lodTier.plants;
  const anyCastShadow = master && (selfBall || otherBalls || props || plants);
  const planetReceive = anyCastShadow && settings.planetReceive;
  const contactSelf = master && settings.contactEnabled && lodTier.selfBall;
  const contactOtherBalls = master && settings.contactEnabled && lodTier.propsAndOtherBalls && settings.otherBalls;

  return {
    tierIndex: master ? lodTier.tierIndex : 3,
    anyCastShadow,
    planetReceive,
    selfBall,
    otherBalls,
    props,
    plants,
    contactSelf,
    contactOtherBalls,
  };
}

export function computeShadowCameraParams(
  ballRadius: number,
  settings: ShadowSettings,
): { frustumHalf: number; lightDist: number; near: number; far: number } {
  const baseHalf = selectShadowTierHalfExtent(ballRadius);
  const frustumHalf = Math.max(18, baseHalf * settings.frustumScale);
  const lightDist = Math.max(settings.lightDist, frustumHalf * 2.15 + ballRadius * 0.6);
  const near = Math.min(Math.max(1, lightDist - 12), settings.camNear);
  const extraSpan = Math.max(0, frustumHalf - 92) * 3.5;
  const far = Math.max(near + 30, settings.camFar + extraSpan, lightDist + frustumHalf * 1.4);
  return { frustumHalf, lightDist, near, far };
}

export function loadShadowSettings(): ShadowSettings {
  try {
    if (typeof window !== 'undefined' && window.localStorage) {
      window.localStorage.removeItem(SHADOW_SETTINGS_STORAGE_KEY);
    }
  } catch {
    // Ignore storage privacy errors
  }
  return { ...DEFAULT_SHADOW_SETTINGS };
}

export function saveShadowSettings(_settings: ShadowSettings): void {
  // Shadow settings are now fixed at DEFAULT_SHADOW_SETTINGS
}
