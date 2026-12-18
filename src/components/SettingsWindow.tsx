import { useRef } from 'react';
import { AudioSettings, DEFAULT_AUDIO_SETTINGS } from '../world/audioSettings';
import {
  DisplaySettings,
  RESOLUTION_SCALE_OPTIONS,
  TARGET_FPS_OPTIONS,
} from '../world/performanceSettings';

interface SettingsWindowProps {
  open: boolean;
  isFullscreen: boolean;
  inMatch: boolean;
  hideMultiplayer?: boolean;
  displaySettings: DisplaySettings;
  audioSettings: AudioSettings;
  onUpdateDisplaySettings: (partial: Partial<DisplaySettings>) => void;
  onUpdateAudioSettings: (partial: Partial<AudioSettings>) => void;
  onPlayUiClick?: () => void;
  onClose: () => void;
  onOpenMultiplayer: () => void;
  onToggleFullscreen: () => void;
  onRestart: () => void;
  onEasterEgg?: () => void;
}

export function SettingsWindow({
  open,
  isFullscreen,
  inMatch,
  hideMultiplayer = false,
  displaySettings,
  audioSettings,
  onUpdateDisplaySettings,
  onUpdateAudioSettings,
  onPlayUiClick,
  onClose,
  onOpenMultiplayer,
  onToggleFullscreen,
  onRestart,
  onEasterEgg,
}: SettingsWindowProps) {
  const titleClicksRef = useRef(0);
  const lastMusicRef = useRef(DEFAULT_AUDIO_SETTINGS.musicVolume);
  const lastSoundRef = useRef(DEFAULT_AUDIO_SETTINGS.soundVolume);

  if (!open) return null;

  const handleTitleClick = () => {
    const next = titleClicksRef.current + 1;
    if (next >= 5) {
      titleClicksRef.current = 0;
      onEasterEgg?.();
    } else {
      titleClicksRef.current = next;
    }
  };

  const musicPct = Math.round(audioSettings.musicVolume * 100);
  const soundPct = Math.round(audioSettings.soundVolume * 100);

  const toggleMusicMute = () => {
    if (audioSettings.musicVolume > 0.005) {
      lastMusicRef.current = audioSettings.musicVolume;
      onUpdateAudioSettings({ musicVolume: 0 });
    } else {
      onUpdateAudioSettings({
        musicVolume: lastMusicRef.current > 0.02 ? lastMusicRef.current : DEFAULT_AUDIO_SETTINGS.musicVolume,
      });
    }
    onPlayUiClick?.();
  };

  const toggleSoundMute = () => {
    if (audioSettings.soundVolume > 0.005) {
      lastSoundRef.current = audioSettings.soundVolume;
      onUpdateAudioSettings({ soundVolume: 0 });
    } else {
      onUpdateAudioSettings({
        soundVolume: lastSoundRef.current > 0.02 ? lastSoundRef.current : DEFAULT_AUDIO_SETTINGS.soundVolume,
      });
      onPlayUiClick?.();
    }
  };

  return (
    <section
      data-testid="settings-window"
      aria-label="Settings"
      onPointerDown={(e) => e.stopPropagation()}
      onTouchStart={(e) => e.stopPropagation()}
      onKeyDown={(e) => e.stopPropagation()}
      className="fixed top-36 sm:top-14 [@media(max-height:540px)]:top-3 right-4 [@media(max-height:540px)]:right-14 z-30 w-[min(22rem,calc(100vw-2rem))] [@media(max-height:540px)]:w-[min(26rem,calc(100vw-11.5rem))] max-h-[calc(100dvh-9.5rem)] sm:max-h-[calc(100dvh-4.25rem)] [@media(max-height:540px)]:max-h-[calc(100dvh-1.5rem)] overflow-y-auto overscroll-contain touch-pan-y rounded-lg bg-zinc-950/95 border border-white/20 shadow-2xl text-white p-3.5 [@media(max-height:540px)]:p-2.5 select-none"
    >
      <div className="flex items-center justify-between mb-3 [@media(max-height:540px)]:mb-2 pb-2 [@media(max-height:540px)]:pb-1.5 border-b border-white/10">
        <h2
          data-testid="settings-title"
          onClick={handleTitleClick}
          className="text-xs font-bold uppercase tracking-wider text-zinc-100 cursor-pointer hover:text-teal-300 transition-colors select-none"
          title="Settings"
        >
          Settings
        </h2>
        <button
          type="button"
          data-testid="settings-close-btn"
          aria-label="Close settings"
          onClick={(e) => {
            e.currentTarget.blur();
            onPlayUiClick?.();
            onClose();
          }}
          className="w-6 h-6 flex items-center justify-center rounded text-zinc-400 hover:text-white hover:bg-white/10 transition-colors cursor-pointer text-sm leading-none"
        >
          ×
        </button>
      </div>

      {/* Graphics & Performance Controls */}
      <div className="space-y-3 [@media(max-height:540px)]:space-y-2 mb-3 [@media(max-height:540px)]:mb-2 pb-3 [@media(max-height:540px)]:pb-2 border-b border-white/10">
        <div>
          <div className="flex items-center justify-between mb-1.5">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-300">
              Resolution
            </span>
            <span className="tabular-nums text-[11px] text-teal-300">
              {displaySettings.resolutionScale.toFixed(1)}x
            </span>
          </div>
          <div className="grid grid-cols-4 gap-1.5" role="group" aria-label="Resolution">
            {RESOLUTION_SCALE_OPTIONS.map((scale) => {
              const active = displaySettings.resolutionScale === scale;
              return (
                <button
                  key={scale}
                  type="button"
                  tabIndex={-1}
                  data-testid={`res-${scale}`}
                  aria-pressed={active}
                  onClick={(e) => {
                    e.currentTarget.blur();
                    onPlayUiClick?.();
                    onUpdateDisplaySettings({ resolutionScale: scale });
                  }}
                  className={`py-1.5 rounded text-xs tabular-nums font-semibold border transition-colors cursor-pointer ${
                    active
                      ? 'bg-teal-500/25 border-teal-400 text-teal-200'
                      : 'bg-white/5 hover:bg-white/15 border-white/15 text-zinc-300'
                  }`}
                >
                  {scale.toFixed(1)}x
                </button>
              );
            })}
          </div>
        </div>

        <div className="grid grid-cols-[1fr_auto_1fr] items-stretch gap-2.5">
          <div className="flex flex-col justify-between min-w-0">
            <div className="flex items-center justify-between mb-1.5 gap-1">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-300">
                FPS
              </span>
              <span className="tabular-nums text-[11px] text-teal-300">
                {displaySettings.targetFps}
              </span>
            </div>
            <div className="grid grid-cols-2 gap-1.5" role="group" aria-label="FPS Limit">
              {TARGET_FPS_OPTIONS.map((fps) => {
                const active = displaySettings.targetFps === fps;
                return (
                  <button
                    key={fps}
                    type="button"
                    tabIndex={-1}
                    data-testid={`fps-${fps}`}
                    aria-pressed={active}
                    onClick={(e) => {
                      e.currentTarget.blur();
                      onPlayUiClick?.();
                      onUpdateDisplaySettings({ targetFps: fps });
                    }}
                    className={`h-8 px-1 rounded text-xs tabular-nums font-semibold border transition-colors cursor-pointer flex items-center justify-center whitespace-nowrap ${
                      active
                        ? 'bg-teal-500/25 border-teal-400 text-teal-200'
                        : 'bg-white/5 hover:bg-white/15 border-white/15 text-zinc-300'
                    }`}
                  >
                    {fps} FPS
                  </button>
                );
              })}
            </div>
          </div>

          <div aria-hidden="true" className="w-px bg-white/15 self-stretch my-0.5" />

          <div className="flex flex-col justify-between min-w-0">
            <div className="flex items-center justify-between mb-1.5 gap-1">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-300">
                Shadows
              </span>
              <span className="tabular-nums text-[11px] text-teal-300">
                {displaySettings.shadowsEnabled ? 'ON' : 'OFF'}
              </span>
            </div>
            <div className="grid grid-cols-2 gap-1.5" role="group" aria-label="Shadows">
              {([false, true] as const).map((enabledOption) => {
                const active = displaySettings.shadowsEnabled === enabledOption;
                return (
                  <button
                    key={enabledOption ? 'on' : 'off'}
                    type="button"
                    tabIndex={-1}
                    data-testid={enabledOption ? 'shadows-on' : 'shadows-off'}
                    aria-pressed={active}
                    onClick={(e) => {
                      e.currentTarget.blur();
                      onPlayUiClick?.();
                      onUpdateDisplaySettings({ shadowsEnabled: enabledOption });
                    }}
                    className={`h-8 px-1 rounded text-xs tabular-nums font-semibold border transition-colors cursor-pointer flex items-center justify-center whitespace-nowrap ${
                      active
                        ? 'bg-teal-500/25 border-teal-400 text-teal-200'
                        : 'bg-white/5 hover:bg-white/15 border-white/15 text-zinc-300'
                    }`}
                  >
                    {enabledOption ? 'ON' : 'OFF'}
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      </div>

      {/* Audio Controls (Music & Sound) */}
      <div className="space-y-2.5 [@media(max-height:540px)]:space-y-1.5 mb-3.5 [@media(max-height:540px)]:mb-2 pb-3 [@media(max-height:540px)]:pb-2 border-b border-white/10">
        <div className="flex items-center gap-2.5">
          <button
            type="button"
            tabIndex={-1}
            data-testid="music-mute-btn"
            aria-label={musicPct === 0 ? 'Unmute music' : 'Mute music'}
            onClick={(e) => {
              e.currentTarget.blur();
              toggleMusicMute();
            }}
            className={`w-7 h-7 shrink-0 flex items-center justify-center rounded border transition-colors cursor-pointer ${
              musicPct > 0
                ? 'bg-white/5 hover:bg-white/15 border-white/15 text-teal-300'
                : 'bg-white/5 hover:bg-white/15 border-white/10 text-zinc-500'
            }`}
          >
            <svg
              viewBox="0 0 24 24"
              className="w-3.5 h-3.5 fill-none stroke-current"
              strokeWidth="2.1"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <path d="M9 18V5l12-2v13" />
              <circle cx="6" cy="18" r="3" />
              <circle cx="18" cy="16" r="3" />
              {musicPct === 0 && <line x1="3" y1="3" x2="21" y2="21" />}
            </svg>
          </button>
          <label
            htmlFor="music-volume-slider"
            className="text-[11px] font-semibold uppercase tracking-wider text-zinc-300 w-11 shrink-0"
          >
            Music
          </label>
          <input
            id="music-volume-slider"
            data-testid="music-slider"
            type="range"
            min={0}
            max={100}
            step={1}
            value={musicPct}
            aria-label="Music volume"
            onChange={(e) => {
              const val = Number(e.target.value) / 100;
              if (val > 0.02) lastMusicRef.current = val;
              onUpdateAudioSettings({ musicVolume: val });
            }}
            className="flex-1 min-w-0 h-1.5 rounded-full bg-white/15 accent-teal-400 cursor-pointer"
          />
          <span
            data-testid="music-pct"
            className="tabular-nums text-[11px] text-teal-300 w-8 text-right shrink-0"
          >
            {musicPct}%
          </span>
        </div>

        <div className="flex items-center gap-2.5">
          <button
            type="button"
            tabIndex={-1}
            data-testid="sound-mute-btn"
            aria-label={soundPct === 0 ? 'Unmute sound effects' : 'Mute sound effects'}
            onClick={(e) => {
              e.currentTarget.blur();
              toggleSoundMute();
            }}
            className={`w-7 h-7 shrink-0 flex items-center justify-center rounded border transition-colors cursor-pointer ${
              soundPct > 0
                ? 'bg-white/5 hover:bg-white/15 border-white/15 text-teal-300'
                : 'bg-white/5 hover:bg-white/15 border-white/10 text-zinc-500'
            }`}
          >
            <svg
              viewBox="0 0 24 24"
              className="w-3.5 h-3.5 fill-none stroke-current"
              strokeWidth="2.1"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
              {soundPct > 0 ? (
                <>
                  <path d="M15.54 8.46a5 5 0 0 1 0 7.07" />
                  <path d="M19.07 4.93a10 10 0 0 1 0 14.14" />
                </>
              ) : (
                <>
                  <line x1="22" y1="9" x2="16" y2="15" />
                  <line x1="16" y1="9" x2="22" y2="15" />
                </>
              )}
            </svg>
          </button>
          <label
            htmlFor="sound-volume-slider"
            className="text-[11px] font-semibold uppercase tracking-wider text-zinc-300 w-11 shrink-0"
          >
            Sound
          </label>
          <input
            id="sound-volume-slider"
            data-testid="sound-slider"
            type="range"
            min={0}
            max={100}
            step={1}
            value={soundPct}
            aria-label="Sound effects volume"
            onChange={(e) => {
              const val = Number(e.target.value) / 100;
              if (val > 0.02) lastSoundRef.current = val;
              onUpdateAudioSettings({ soundVolume: val });
            }}
            className="flex-1 min-w-0 h-1.5 rounded-full bg-white/15 accent-teal-400 cursor-pointer"
          />
          <span
            data-testid="sound-pct"
            className="tabular-nums text-[11px] text-teal-300 w-8 text-right shrink-0"
          >
            {soundPct}%
          </span>
        </div>
      </div>

      {/* Action Buttons */}
      <div className={`grid gap-1.5 ${hideMultiplayer ? 'grid-cols-2' : 'grid-cols-3'}`}>
        {!hideMultiplayer && (
          <button
            type="button"
            tabIndex={-1}
            data-testid="multiplayer-btn"
            aria-label="Multiplayer"
            onClick={(e) => {
              e.currentTarget.blur();
              onPlayUiClick?.();
              onOpenMultiplayer();
            }}
            className="relative flex flex-col items-center justify-center gap-1 py-2 [@media(max-height:540px)]:py-1.5 px-1.5 rounded bg-white/5 hover:bg-white/15 active:scale-95 border border-white/15 text-[11px] font-medium text-zinc-100 transition-colors cursor-pointer"
          >
            <svg
              viewBox="0 0 24 24"
              className="w-4 h-4 fill-none stroke-current"
              strokeWidth="2.1"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2" />
              <circle cx="9" cy="7" r="4" />
              <path d="M22 21v-2a4 4 0 0 0-3-3.87" />
              <path d="M16 3.13a4 4 0 0 1 0 7.75" />
            </svg>
            <span>Multiplayer</span>
            {inMatch && (
              <span className="absolute top-1.5 right-1.5 w-2 h-2 rounded-full bg-emerald-400" />
            )}
          </button>
        )}

        <button
          type="button"
          tabIndex={-1}
          data-testid="fullscreen-btn"
          aria-label="Fullscreen"
          onClick={(e) => {
            e.currentTarget.blur();
            onPlayUiClick?.();
            onToggleFullscreen();
          }}
          className="flex flex-col items-center justify-center gap-1 py-2 [@media(max-height:540px)]:py-1.5 px-1.5 rounded bg-white/5 hover:bg-white/15 active:scale-95 border border-white/15 text-[11px] font-medium text-zinc-100 transition-colors cursor-pointer"
        >
          {isFullscreen ? (
            <svg viewBox="0 0 24 24" className="w-4 h-4 fill-none stroke-current" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M8 3v3a2 2 0 0 1-2 2H3m18 0h-3a2 2 0 0 1-2-2V3m0 18v-3a2 2 0 0 1 2-2h3M3 16h3a2 2 0 0 1 2 2v3" />
            </svg>
          ) : (
            <svg viewBox="0 0 24 24" className="w-4 h-4 fill-none stroke-current" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M8 3H5a2 2 0 0 0-2 2v3m18 0V5a2 2 0 0 0-2-2h-3m0 18h3a2 2 0 0 0 2-2v-3M3 16v3a2 2 0 0 0 2 2h3" />
            </svg>
          )}
          <span>{isFullscreen ? 'Exit' : 'Fullscreen'}</span>
        </button>

        <button
          type="button"
          tabIndex={-1}
          data-testid="reset-btn"
          aria-label="Restart"
          onClick={(e) => {
            e.currentTarget.blur();
            onPlayUiClick?.();
            onRestart();
          }}
          className="flex flex-col items-center justify-center gap-1 py-2 [@media(max-height:540px)]:py-1.5 px-1.5 rounded bg-white/5 hover:bg-white/15 active:scale-95 border border-white/15 text-[11px] font-medium text-zinc-100 transition-colors cursor-pointer"
        >
          <svg viewBox="0 0 24 24" className="w-4 h-4 fill-none stroke-current" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
            <path d="M3 12a9 9 0 1 0 3-6.7L3 8" />
            <path d="M3 3v5h5" />
          </svg>
          <span>Restart</span>
        </button>
      </div>
    </section>
  );
}
