export interface SkyDomeRenderConfig {
  transparent: boolean;
  opacityMul: number;
  alphaValue: number;
  renderOrder: number;
  outerBlackVisible: boolean;
}

export function getSkyDomeRenderConfig(): SkyDomeRenderConfig {
  return {
    transparent: false,
    opacityMul: 0.94,
    alphaValue: 1.0,
    renderOrder: 0.5,
    outerBlackVisible: false,
  };
}

/** Strict detection for genuine software WebGL renderers without false positives on real GPUs */
export function isSoftwareRendererString(rendererName: string): boolean {
  if (!rendererName) return false;
  return /SwiftShader|llvmpipe|softpipe|Microsoft Basic Render|Software Rasterizer|WARP/i.test(
    rendererName,
  );
}

/** Base 1.0x pixel budget (1280x720) so phones keep native sharpness while 1080p/1440p/4K PCs stay fast */
export const BASE_1X_PIXEL_BUDGET = 1280 * 720;

export function computeRenderPixelRatio(
  width: number,
  height: number,
  resolutionScale: number,
  maxTextureSize: number,
): number {
  const safeW = Math.max(1, width);
  const safeH = Math.max(1, height);
  const maxTex = Math.max(2048, maxTextureSize || 4096);
  const maxSafePr = Math.min(maxTex / safeW, maxTex / safeH);
  const pixelBudget = BASE_1X_PIXEL_BUDGET * Math.max(0.25, resolutionScale);
  const budgetPr = Math.sqrt(pixelBudget / (safeW * safeH));
  return Math.max(0.25, Math.min(resolutionScale, budgetPr, maxSafePr));
}

export type ResolutionScaleOption = 0.5 | 1 | 1.5 | 2;
export type TargetFpsOption = 30 | 60;

export const RESOLUTION_SCALE_OPTIONS: readonly ResolutionScaleOption[] = [0.5, 1, 1.5, 2];
export const TARGET_FPS_OPTIONS: readonly TargetFpsOption[] = [30, 60];

export interface DisplaySettings {
  resolutionScale: ResolutionScaleOption;
  targetFps: TargetFpsOption;
  shadowsEnabled: boolean;
}

export const DISPLAY_SETTINGS_STORAGE_KEY = 'rollsphere_display_settings_v1';

export const DEFAULT_DISPLAY_SETTINGS: DisplaySettings = {
  resolutionScale: 1,
  targetFps: 60,
  shadowsEnabled: false,
};

export function sanitizeDisplaySettings(
  input: Partial<DisplaySettings> | null | undefined,
): DisplaySettings {
  const src = input ?? {};
  const rawScale = Number(src.resolutionScale);
  const resolutionScale: ResolutionScaleOption =
    rawScale === 0.5 || rawScale === 1 || rawScale === 1.5 || rawScale === 2
      ? rawScale
      : DEFAULT_DISPLAY_SETTINGS.resolutionScale;

  const rawFps = Number(src.targetFps);
  const targetFps: TargetFpsOption =
    rawFps === 30 || rawFps === 60 ? rawFps : DEFAULT_DISPLAY_SETTINGS.targetFps;

  const shadowsEnabled =
    typeof src.shadowsEnabled === 'boolean'
      ? src.shadowsEnabled
      : DEFAULT_DISPLAY_SETTINGS.shadowsEnabled;

  return {
    resolutionScale,
    targetFps,
    shadowsEnabled,
  };
}

export function loadDisplaySettings(): DisplaySettings {
  try {
    if (typeof window !== 'undefined' && window.localStorage) {
      const raw = window.localStorage.getItem(DISPLAY_SETTINGS_STORAGE_KEY);
      if (raw) {
        return sanitizeDisplaySettings(JSON.parse(raw) as Partial<DisplaySettings>);
      }
    }
  } catch {
    // Ignore storage/parse errors
  }
  return { ...DEFAULT_DISPLAY_SETTINGS };
}

export function saveDisplaySettings(settings: DisplaySettings): DisplaySettings {
  const clean = sanitizeDisplaySettings(settings);
  try {
    if (typeof window !== 'undefined' && window.localStorage) {
      window.localStorage.setItem(DISPLAY_SETTINGS_STORAGE_KEY, JSON.stringify(clean));
    }
  } catch {
    // Ignore storage quota/privacy errors
  }
  return clean;
}

