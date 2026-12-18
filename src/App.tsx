import { useEffect, useRef, useState } from 'react';
import type { PointerEvent as ReactPointerEvent } from 'react';
import { ActiveJoystickState, DynamicJoystick } from './components/DynamicJoystick';
import { MatchedOpponentInfo, MultiplayerWindow } from './components/MultiplayerWindow';
import { SettingsWindow } from './components/SettingsWindow';
import {
  BALL_HEIGHT_UNITS,
  GENERAL_UPDATE_INTERVAL_SEC,
  JOYSTICK_SIZE_PX,
} from './world/constants';
import type { ClientToServerMessage, ServerToClientMessage } from './world/multiplayerTypes';
import {
  AudioSettings,
  loadAudioSettings,
  saveAudioSettings,
} from './world/audioSettings';
import {
  DisplaySettings,
  loadDisplaySettings,
  saveDisplaySettings,
} from './world/performanceSettings';
import { computeJoystickOutput, formatOrbCount, formatOrdinalRank } from './world/terrainMath';
import { SoloVictoryInfo, WorldEngine } from './world/WorldEngine';

const IS_ITCH_SINGLEPLAYER = import.meta.env.VITE_ITCH_SINGLEPLAYER === 'true';

const INITIAL_JOYSTICK: ActiveJoystickState = {
  active: false,
  originX: 0,
  originY: 0,
  knobOffsetX: 0,
  knobOffsetY: 0,
};

interface HudMetrics {
  diameter: string;
  timeStr: string;
  speed: string;
  orbs: string;
  biggest: string;
  balls: number;
}

const INITIAL_HUD: HudMetrics = {
  diameter: BALL_HEIGHT_UNITS.toFixed(1),
  timeStr: '00:00',
  speed: '0.0',
  orbs: '0',
  biggest: '1st',
  balls: 51,
};

export default function App() {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const engineRef = useRef<WorldEngine | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const selfPlayerIdRef = useRef<string | null>(null);

  const joyPointerIdRef = useRef<number | null>(null);
  const joyOriginRef = useRef<{ x: number; y: number }>({ x: 0, y: 0 });

  const [joystickState, setJoystickState] = useState<ActiveJoystickState>(INITIAL_JOYSTICK);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [hud, setHud] = useState<HudMetrics>(INITIAL_HUD);
  const [isLoading, setIsLoading] = useState(true);
  const [loadingMessage, setLoadingMessage] = useState('Loading World...');

  const [settingsOpen, setSettingsOpen] = useState(false);
  const [displaySettings, setDisplaySettings] = useState<DisplaySettings>(() =>
    loadDisplaySettings(),
  );
  const [audioSettings, setAudioSettings] = useState<AudioSettings>(() =>
    loadAudioSettings(),
  );
  const [mpOpen, setMpOpen] = useState(false);
  const [wsStatus, setWsStatus] = useState<'connecting' | 'online' | 'offline'>('connecting');
  const [myCode, setMyCode] = useState('');
  const [inMatch, setInMatch] = useState(false);
  const [opponents, setOpponents] = useState<MatchedOpponentInfo[]>([]);
  const [mpError, setMpError] = useState<string | null>(null);
  const [mpNotice, setMpNotice] = useState<string | null>(null);
  const [awaitingStart, setAwaitingStart] = useState(true);
  const [victoryInfo, setVictoryInfo] = useState<SoloVictoryInfo | null>(null);

  const soloResetTimerRef = useRef<number | null>(null);
  const soloResetRafRef = useRef<number>(0);
  const mpReadyRafRef = useRef<number>(0);
  const pendingMpMatchRef = useRef<{ roomId: string; matchSeq: number } | null>(null);
  const inMatchRef = useRef(false);

  const sendWsMessage = (msg: ClientToServerMessage) => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(msg));
    }
  };

  const triggerSoloResetTransition = (message = 'Loading World...') => {
    const engine = engineRef.current;
    if (!engine) return;
    if (soloResetTimerRef.current !== null) {
      clearTimeout(soloResetTimerRef.current);
      soloResetTimerRef.current = null;
    }
    cancelAnimationFrame(soloResetRafRef.current);

    joyPointerIdRef.current = null;
    setJoystickState(INITIAL_JOYSTICK);
    setSettingsOpen(false);
    setVictoryInfo(null);
    setAwaitingStart(true);
    setLoadingMessage(message);
    setIsLoading(true);
    document.body.dataset.state = 'loading';
    engine.setPaused(true);

    soloResetRafRef.current = requestAnimationFrame(() => {
      if (!engineRef.current) return;
      engineRef.current.resetWorld();
      setHud(INITIAL_HUD);
      soloResetTimerRef.current = window.setTimeout(() => {
        soloResetTimerRef.current = null;
        if (!engineRef.current || pendingMpMatchRef.current) return;
        engineRef.current.setPaused(false);
        setIsLoading(false);
        document.body.dataset.state = 'playing';
      }, 420);
    });
  };
  const soloResetRef = useRef(triggerSoloResetTransition);
  soloResetRef.current = triggerSoloResetTransition;

  // Persistent WebSocket lifecycle & fullscreen listener
  useEffect(() => {
    let unmounted = false;
    let reconnectTimer: number | null = null;

    const onFullscreenChange = () => {
      setIsFullscreen(Boolean(document.fullscreenElement));
    };
    document.addEventListener('fullscreenchange', onFullscreenChange);

    const connectWs = () => {
      if (unmounted || IS_ITCH_SINGLEPLAYER) return;
      setWsStatus('connecting');
      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const ws = new WebSocket(`${proto}//${window.location.host}/ws`);
      wsRef.current = ws;

      ws.onopen = () => {
        if (unmounted) return;
        setWsStatus('online');
      };

      ws.onmessage = (ev) => {
        if (unmounted) return;
        let msg: ServerToClientMessage;
        try {
          msg = JSON.parse(String(ev.data)) as ServerToClientMessage;
        } catch {
          return;
        }

        if (msg.type === 'welcome') {
          selfPlayerIdRef.current = msg.playerId;
          setMyCode(msg.code);
          setWsStatus('online');
          return;
        }

        if (msg.type === 'match:error') {
          setMpError(msg.message);
          return;
        }

        const engine = engineRef.current;
        if (!engine) return;

        if (msg.type === 'match:start') {
          if (soloResetTimerRef.current !== null) {
            clearTimeout(soloResetTimerRef.current);
            soloResetTimerRef.current = null;
          }
          cancelAnimationFrame(soloResetRafRef.current);
          cancelAnimationFrame(mpReadyRafRef.current);

          selfPlayerIdRef.current = msg.selfPlayerId;
          pendingMpMatchRef.current = { roomId: msg.roomId, matchSeq: msg.matchSeq };
          inMatchRef.current = true;
          setMpError(null);
          setMpNotice(msg.reason ?? 'Matched! Waiting for all players to load...');
          setSettingsOpen(false);
          setVictoryInfo(null);
          setAwaitingStart(true);
          setInMatch(true);
          setOpponents(
            msg.players
              .filter((p) => p.id !== msg.selfPlayerId)
              .map((p) => ({
                id: p.id,
                code: p.code,
                colorHex: p.colorHex,
                ballRadius: p.ballRadius,
                collectedOrbs: p.collectedOrbs,
                alive: p.alive,
              })),
          );

          joyPointerIdRef.current = null;
          setJoystickState(INITIAL_JOYSTICK);
          setLoadingMessage(msg.reason ? 'Restarting Match...' : 'Waiting for Players...');
          setIsLoading(true);
          document.body.dataset.state = 'loading';

          engine.startMultiplayerMatch({
            selfPlayerId: msg.selfPlayerId,
            matchSeq: msg.matchSeq,
            elapsedTime: msg.elapsedTime,
            players: msg.players,
            orbs: msg.orbs,
            ai: msg.ai,
            destroyedObstacleIds: msg.destroyedObstacleIds,
          });
          setHud({
            ...INITIAL_HUD,
            balls: 50 + msg.players.length,
          });

          const readyRoomId = msg.roomId;
          const readySeq = msg.matchSeq;
          mpReadyRafRef.current = requestAnimationFrame(() => {
            if (unmounted) return;
            mpReadyRafRef.current = requestAnimationFrame(() => {
              if (unmounted) return;
              const pending = pendingMpMatchRef.current;
              if (!pending || pending.roomId !== readyRoomId || pending.matchSeq !== readySeq) {
                return;
              }
              sendWsMessage({
                type: 'match:ready',
                roomId: readyRoomId,
                matchSeq: readySeq,
              });
            });
          });
          return;
        }

        if (msg.type === 'match:begin') {
          const pending = pendingMpMatchRef.current;
          if (pending && pending.roomId === msg.roomId && pending.matchSeq === msg.matchSeq) {
            pendingMpMatchRef.current = null;
            setMpNotice('Matched & Synced!');
            setIsLoading(false);
            document.body.dataset.state = 'playing';
            engine.beginMultiplayerMatch();
          }
          return;
        }

        if (msg.type === 'room:state') {
          engine.applyMultiplayerState({
            matchSeq: msg.matchSeq,
            elapsedTime: msg.elapsedTime,
            players: msg.players,
            ai: msg.ai,
          });
          const myId = selfPlayerIdRef.current;
          setOpponents(
            msg.players
              .filter((p) => p.id !== myId)
              .map((p) => ({
                id: p.id,
                code: p.code,
                colorHex: p.colorHex,
                ballRadius: p.ballRadius,
                collectedOrbs: p.collectedOrbs,
                alive: p.alive,
              })),
          );
          return;
        }

        if (msg.type === 'orb:collected') {
          engine.applyRemoteOrbCollected(msg);
          return;
        }

        if (msg.type === 'obstacle:smashed') {
          engine.applyRemoteObstaclesSmashed(msg.ids, msg.impactDir);
          return;
        }

        if (msg.type === 'meteor:spawn') {
          engine.handleMeteorSpawn(msg);
          return;
        }

        if (msg.type === 'meteor:impact') {
          engine.handleMeteorImpact(msg);
          return;
        }

        if (msg.type === 'player:eaten') {
          engine.handlePlayerEaten(msg);
          if (msg.victimId === selfPlayerIdRef.current) {
            setMpNotice(`Eaten by ${msg.killerCode} — restarting match...`);
          }
          return;
        }

        if (msg.type === 'match:ended') {
          pendingMpMatchRef.current = null;
          cancelAnimationFrame(mpReadyRafRef.current);
          inMatchRef.current = false;
          setInMatch(false);
          setOpponents([]);
          setMpNotice(msg.reason);
          setIsLoading(false);
          document.body.dataset.state = 'playing';
          engine.exitMultiplayerMode();
          setHud(INITIAL_HUD);
        }
      };

      ws.onclose = () => {
        if (unmounted) return;
        setWsStatus('offline');
        if (inMatchRef.current || pendingMpMatchRef.current) {
          pendingMpMatchRef.current = null;
          cancelAnimationFrame(mpReadyRafRef.current);
          inMatchRef.current = false;
          setInMatch(false);
          setIsLoading(false);
          document.body.dataset.state = 'playing';
          engineRef.current?.exitMultiplayerMode();
          setMpNotice('Disconnected from match.');
          setHud(INITIAL_HUD);
        }
        setOpponents([]);
        reconnectTimer = window.setTimeout(connectWs, 2500);
      };

      ws.onerror = () => {
        // Closed handler triggers reconnect cleanly
      };
    };

    if (!IS_ITCH_SINGLEPLAYER) {
      connectWs();
    }

    return () => {
      unmounted = true;
      cancelAnimationFrame(mpReadyRafRef.current);
      if (reconnectTimer !== null) clearTimeout(reconnectTimer);
      wsRef.current?.close();
      wsRef.current = null;
      document.removeEventListener('fullscreenchange', onFullscreenChange);
    };
  }, []);

  // World Engine lifecycle (0.2s general HUD cadence; multiplayer sync remains instant)
  useEffect(() => {
    document.body.dataset.state = 'loading';
    setIsLoading(true);
    const mountEl = mountRef.current;
    if (!mountEl) return;

    let unmounted = false;
    let engine: WorldEngine | null = null;
    let interval: number | null = null;
    let readyTimer: number | null = null;
    let initTimer: number | null = null;
    let initRaf = 0;

    const autostart = window.location.search.includes('autostart=1');
    const loadStartedAt = performance.now();

    initRaf = requestAnimationFrame(() => {
      if (unmounted) return;
      initTimer = window.setTimeout(() => {
        if (unmounted) return;

        const world = new WorldEngine(mountEl, {});
        world.setPaused(true);
        engine = world;
        engineRef.current = world;
        setHud(INITIAL_HUD);

        world.setMultiplayerCallbacks({
          onSendPlayerState: (state) => {
            sendWsMessage({
              type: 'player:state',
              epoch: state.epoch,
              dir: state.dir,
              radius: state.radius,
              velTan: state.velTan,
              forwardTan: state.forwardTan,
            });
          },
          onCollectOrbs: (indices, dir, radius) => {
            if (indices.length > 0) {
              sendWsMessage({ type: 'orb:collect', indices, dir, radius });
            }
          },
          onSmashObstacles: (ids, impactDir) => {
            if (ids.length > 0) {
              sendWsMessage({ type: 'obstacle:smash', ids, impactDir });
            }
          },
          onSoloPlayerDied: () => {
            soloResetRef.current('Loading World...');
          },
          onSoloVictory: (info) => {
            setSettingsOpen(false);
            setMpOpen(false);
            setAwaitingStart(false);
            setVictoryInfo(info);
          },
          onSoloVictoryReset: () => {
            soloResetRef.current('Loading World...');
          },
        });

        interval = window.setInterval(() => {
          if (!engine) return;
          const snap = engine.getSnapshot();
          const mins = Math.floor(snap.elapsedTime / 60);
          const secs = Math.floor(snap.elapsedTime % 60);
          const timeStr = `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
          const nextHud = {
            diameter: snap.ballDiameter.toFixed(1),
            timeStr,
            speed: snap.speed.toFixed(1),
            orbs: formatOrbCount(snap.collectedOrbs),
            biggest: formatOrdinalRank(snap.biggestRank),
            balls: snap.totalBallsCount,
          };
          setAwaitingStart((prev) => (prev === snap.awaitingStart ? prev : snap.awaitingStart));
          setHud((prev) =>
            prev.diameter === nextHud.diameter &&
            prev.timeStr === nextHud.timeStr &&
            prev.speed === nextHud.speed &&
            prev.orbs === nextHud.orbs &&
            prev.biggest === nextHud.biggest &&
            prev.balls === nextHud.balls
              ? prev
              : nextHud,
          );
        }, GENERAL_UPDATE_INTERVAL_SEC * 1000);

        const minHoldMs = autostart ? 0 : 450;
        const elapsedLoadMs = performance.now() - loadStartedAt;
        const remainingMs = Math.max(0, minHoldMs - elapsedLoadMs);
        const finishLoading = () => {
          if (unmounted || pendingMpMatchRef.current || inMatchRef.current) return;
          world.setPaused(false);
          setIsLoading(false);
          document.body.dataset.state = 'playing';
        };
        if (remainingMs === 0) {
          finishLoading();
        } else {
          readyTimer = window.setTimeout(finishLoading, remainingMs);
        }
      }, 24);
    });

    return () => {
      unmounted = true;
      cancelAnimationFrame(initRaf);
      cancelAnimationFrame(soloResetRafRef.current);
      if (initTimer !== null) clearTimeout(initTimer);
      if (readyTimer !== null) clearTimeout(readyTimer);
      if (soloResetTimerRef.current !== null) clearTimeout(soloResetTimerRef.current);
      if (interval !== null) clearInterval(interval);
      engine?.dispose();
      engineRef.current = null;
    };
  }, []);

  const maxJoyRadius = JOYSTICK_SIZE_PX / 2; // 32px = 1 unit

  const handleJoystickPointerDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    engineRef.current?.unlockAudio();
    if (joyPointerIdRef.current !== null) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    joyPointerIdRef.current = e.pointerId;
    joyOriginRef.current = { x: e.clientX, y: e.clientY };

    setJoystickState({
      active: true,
      originX: e.clientX,
      originY: e.clientY,
      knobOffsetX: 0,
      knobOffsetY: 0,
    });
    engineRef.current?.setJoystickInput(0, 0);
  };

  const handleJoystickPointerMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (joyPointerIdRef.current !== e.pointerId) return;
    const dx = e.clientX - joyOriginRef.current.x;
    const dy = e.clientY - joyOriginRef.current.y;
    const out = computeJoystickOutput(dx, dy, maxJoyRadius);

    setJoystickState((prev) =>
      prev.active
        ? {
            ...prev,
            knobOffsetX: out.knobOffsetX,
            knobOffsetY: out.knobOffsetY,
          }
        : prev,
    );
    engineRef.current?.setJoystickInput(out.x, out.y);
  };

  const releaseJoystickPointer = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (joyPointerIdRef.current !== e.pointerId) return;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    joyPointerIdRef.current = null;
    setJoystickState(INITIAL_JOYSTICK);
    engineRef.current?.setJoystickInput(0, 0);
  };

  const triggerReset = () => {
    if (inMatch) {
      pendingMpMatchRef.current = null;
      cancelAnimationFrame(mpReadyRafRef.current);
      inMatchRef.current = false;
      sendWsMessage({ type: 'match:leave' });
      setInMatch(false);
      setOpponents([]);
      setMpNotice('Left multiplayer match.');
      engineRef.current?.exitMultiplayerMode();
      setIsLoading(false);
      document.body.dataset.state = 'playing';
      setHud(INITIAL_HUD);
    } else {
      engineRef.current?.playWorldReset();
      triggerSoloResetTransition('Loading World...');
    }
  };

  const triggerToggleFullscreen = async () => {
    try {
      if (!document.fullscreenElement) {
        await document.documentElement.requestFullscreen();
      } else {
        await document.exitFullscreen();
      }
    } catch {
      // Ignore if fullscreen is blocked by embed/sandbox policy
    }
  };

  const handleJoinByCode = (targetCode: string) => {
    setMpError(null);
    setMpNotice(null);
    sendWsMessage({ type: 'match:join', targetCode });
  };

  const handleLeaveMatch = () => {
    pendingMpMatchRef.current = null;
    cancelAnimationFrame(mpReadyRafRef.current);
    inMatchRef.current = false;
    sendWsMessage({ type: 'match:leave' });
    setInMatch(false);
    setOpponents([]);
    setMpError(null);
    setMpNotice('Returned to solo world.');
    setIsLoading(false);
    document.body.dataset.state = 'playing';
    engineRef.current?.exitMultiplayerMode();
    setHud(INITIAL_HUD);
  };

  const handleUpdateDisplaySettings = (partial: Partial<DisplaySettings>) => {
    if (engineRef.current) {
      const updated = engineRef.current.updateDisplaySettings(partial);
      setDisplaySettings(updated);
    } else {
      setDisplaySettings((prev) => saveDisplaySettings({ ...prev, ...partial }));
    }
  };

  const handleUpdateAudioSettings = (partial: Partial<AudioSettings>) => {
    if (engineRef.current) {
      const updated = engineRef.current.updateAudioSettings(partial);
      setAudioSettings(updated);
    } else {
      setAudioSettings((prev) => saveAudioSettings({ ...prev, ...partial }));
    }
  };

  return (
    <main className="fixed inset-0 w-full h-full overflow-hidden select-none">
      {/* Isolated WebGL mount container */}
      <div ref={mountRef} className="absolute inset-0 w-full h-full" />

      {/* Full-viewport dynamic 64x64px (2x2 units) touch/drag joystick zone */}
      <div
        data-testid="joystick-zone"
        onPointerDown={handleJoystickPointerDown}
        onPointerMove={handleJoystickPointerMove}
        onPointerUp={releaseJoystickPointer}
        onPointerCancel={releaseJoystickPointer}
        className="fixed inset-0 z-10 touch-none cursor-crosshair"
      />

      {/* Frameless top-left vertically stacked status counter: 16px text height, white font with black under-layer */}
      <div
        data-testid="hud-counter"
        aria-label="Game Status"
        className="fixed top-3.5 left-4 z-20 pointer-events-none select-none tabular-nums text-[14px] leading-[18px] font-bold tracking-[0.01em]"
      >
        <div
          className="absolute inset-0 flex flex-col text-black pointer-events-none"
          style={{
            textShadow: `
              -1.5px -1.5px 0 #000,
               1.5px -1.5px 0 #000,
              -1.5px  1.5px 0 #000,
               1.5px  1.5px 0 #000,
               0px 2px 4px #000
            `,
          }}
        >
          <span>Diameter: {hud.diameter}</span>
          <span>Biggest: {hud.biggest}</span>
          <span>Time: {hud.timeStr}</span>
          <span>Speed: {hud.speed}</span>
          <span>Orbs: {hud.orbs}</span>
          <span>Balls: {hud.balls}</span>
        </div>
        <div className="relative flex flex-col text-white drop-shadow-[0_1px_2px_rgba(0,0,0,1)]">
          <span>Diameter: {hud.diameter}</span>
          <span>Biggest: {hud.biggest}</span>
          <span>Time: {hud.timeStr}</span>
          <span>Speed: {hud.speed}</span>
          <span>Orbs: {hud.orbs}</span>
          <span>Balls: {hud.balls}</span>
        </div>
      </div>

      {/* Top-right Settings Icon */}
      <button
        type="button"
        tabIndex={-1}
        data-testid="settings-btn"
        aria-label="Settings"
        title="Settings"
        aria-expanded={settingsOpen}
        onPointerDown={(e) => e.stopPropagation()}
        onClick={(e) => {
          e.currentTarget.blur();
          engineRef.current?.unlockAudio();
          engineRef.current?.playUiClick();
          setMpOpen(false);
          setSettingsOpen((v) => !v);
        }}
        className="fixed top-3.5 right-4 z-30 w-8 h-8 flex items-center justify-center rounded bg-black/65 hover:bg-black/85 active:scale-95 text-white border border-white/25 transition-colors cursor-pointer"
      >
        <svg
          viewBox="0 0 24 24"
          className="w-4 h-4 fill-none stroke-current"
          strokeWidth="2.1"
          strokeLinecap="round"
          strokeLinejoin="round"
        >
          <circle cx="12" cy="12" r="3" />
          <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z" />
        </svg>
        {inMatch && (
          <span className="absolute -top-0.5 -right-0.5 w-2.5 h-2.5 rounded-full bg-emerald-400 border border-black" />
        )}
      </button>

      {/* Settings Drawer with display options, audio sliders, and action buttons */}
      <SettingsWindow
        open={settingsOpen}
        isFullscreen={isFullscreen}
        inMatch={inMatch}
        hideMultiplayer={IS_ITCH_SINGLEPLAYER}
        displaySettings={displaySettings}
        audioSettings={audioSettings}
        onUpdateDisplaySettings={handleUpdateDisplaySettings}
        onUpdateAudioSettings={handleUpdateAudioSettings}
        onPlayUiClick={() => engineRef.current?.playUiClick()}
        onClose={() => setSettingsOpen(false)}
        onOpenMultiplayer={() => {
          setSettingsOpen(false);
          setMpError(null);
          setMpOpen(true);
        }}
        onToggleFullscreen={triggerToggleFullscreen}
        onRestart={triggerReset}
        onEasterEgg={() => engineRef.current?.triggerGrowthBoostEasterEgg()}
      />

      {/* Compact Multiplayer Code Matchmaking Popover */}
      {!IS_ITCH_SINGLEPLAYER && (
        <MultiplayerWindow
          open={mpOpen}
          wsStatus={wsStatus}
          myCode={myCode}
          inMatch={inMatch}
          opponents={opponents}
          errorMsg={mpError}
          noticeMsg={mpNotice}
          onClose={() => setMpOpen(false)}
          onJoinByCode={handleJoinByCode}
          onLeaveMatch={handleLeaveMatch}
        />
      )}

      {/* Dynamic floating joystick rendered at touch coordinates */}
      <DynamicJoystick state={joystickState} />

      {/* Idle start prompt before player presses first movement key / joystick */}
      {!isLoading && !victoryInfo && awaitingStart && !settingsOpen && !mpOpen && (
        <div
          data-testid="idle-start-hint"
          className="fixed bottom-6 [@media(max-height:520px)]:bottom-3 left-1/2 -translate-x-1/2 z-20 pointer-events-none select-none text-center px-3 whitespace-nowrap"
        >
          <p className="text-xs sm:text-sm font-bold tracking-[0.14em] uppercase text-white/95 drop-shadow-[0_2px_6px_rgba(0,0,0,0.95)]">
            Press WASD / Arrow Keys or Drag to Start
          </p>
        </div>
      )}

      {/* Cinematic Last-Ball Victory Overlay */}
      {victoryInfo && (
        <div
          data-testid="victory-banner"
          className="fixed inset-0 z-40 pointer-events-none select-none flex flex-col justify-between overflow-hidden"
        >
          <div className="h-10 sm:h-14 bg-gradient-to-b from-black/85 via-black/45 to-transparent" />

          <div className="relative flex flex-col items-center justify-center px-4 text-center animate-victory-in">
            <div className="absolute -inset-x-24 -inset-y-12 bg-[radial-gradient(ellipse_at_center,rgba(251,191,36,0.22)_0%,rgba(20,184,166,0.12)_45%,transparent_72%)]" />
            <p className="relative text-[11px] sm:text-xs font-extrabold tracking-[0.34em] uppercase text-amber-300 drop-shadow-[0_2px_8px_rgba(0,0,0,0.95)] mb-1">
              Last Ball Standing
            </p>
            <h1 className="relative text-4xl sm:text-6xl font-black tracking-[0.12em] uppercase bg-gradient-to-b from-amber-100 via-amber-300 to-emerald-300 bg-clip-text text-transparent drop-shadow-[0_4px_20px_rgba(0,0,0,0.85)]">
              Victory
            </h1>
            <div className="relative mt-2 flex items-center gap-4 text-xs sm:text-sm font-bold tracking-wide text-white/95 drop-shadow-[0_2px_6px_rgba(0,0,0,0.95)] tabular-nums">
              <span>Diameter {victoryInfo.diameter.toFixed(1)}</span>
              <span className="text-amber-300/75">•</span>
              <span>Orbs {formatOrbCount(victoryInfo.orbs)}</span>
              <span className="text-amber-300/75">•</span>
              <span>
                Time{' '}
                {`${Math.floor(victoryInfo.elapsedTime / 60)
                  .toString()
                  .padStart(2, '0')}:${Math.floor(victoryInfo.elapsedTime % 60)
                  .toString()
                  .padStart(2, '0')}`}
              </span>
            </div>
            <div className="relative mt-3 w-48 sm:w-64 h-1 rounded-full bg-white/20 overflow-hidden shadow-[0_0_12px_rgba(0,0,0,0.7)]">
              <div className="w-full h-full bg-gradient-to-r from-amber-300 to-emerald-300 animate-victory-countdown" />
            </div>
            <p className="relative mt-1.5 text-[10px] sm:text-[11px] font-semibold tracking-[0.2em] uppercase text-teal-100/85 drop-shadow-[0_1px_4px_rgba(0,0,0,0.95)]">
              Starting New Round...
            </p>
          </div>

          <div className="h-10 sm:h-14 bg-gradient-to-t from-black/85 via-black/45 to-transparent" />
        </div>
      )}

      {/* Simple Game Launch Loading Screen */}
      <div
        data-testid="loading-screen"
        aria-hidden={!isLoading}
        className={`fixed inset-0 z-50 flex flex-col items-center justify-center bg-[#06161a] text-white ${
          isLoading
            ? 'opacity-100 pointer-events-auto'
            : 'opacity-0 pointer-events-none transition-opacity duration-200'
        }`}
      >
        <div className="relative flex items-center justify-center w-14 h-14 mb-4">
          <div className="absolute inset-0 rounded-full border-2 border-teal-400/20" />
          <div className="absolute inset-0 rounded-full border-2 border-transparent border-t-teal-400 animate-spin" />
          <div className="w-6 h-6 rounded-full bg-gradient-to-br from-emerald-500/80 to-amber-700/80 shadow-[0_0_16px_rgba(45,212,191,0.35)]" />
        </div>
        <p
          data-testid="loading-message"
          className="text-xs font-semibold tracking-[0.2em] uppercase text-teal-100/90"
        >
          {loadingMessage}
        </p>
      </div>
    </main>
  );
}
