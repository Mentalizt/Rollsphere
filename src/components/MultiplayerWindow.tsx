import { useState } from 'react';

export interface MatchedOpponentInfo {
  id: string;
  code: string;
  colorHex: number;
  ballRadius: number;
  collectedOrbs: number;
  alive: boolean;
}

interface MultiplayerWindowProps {
  open: boolean;
  wsStatus: 'connecting' | 'online' | 'offline';
  myCode: string;
  inMatch: boolean;
  opponents: MatchedOpponentInfo[];
  errorMsg: string | null;
  noticeMsg: string | null;
  onClose: () => void;
  onJoinByCode: (targetCode: string) => void;
  onLeaveMatch: () => void;
}

export function MultiplayerWindow({
  open,
  wsStatus,
  myCode,
  inMatch,
  opponents,
  errorMsg,
  noticeMsg,
  onClose,
  onJoinByCode,
  onLeaveMatch,
}: MultiplayerWindowProps) {
  const [targetCode, setTargetCode] = useState('');
  const [copied, setCopied] = useState(false);

  if (!open) return null;

  const handleCopy = async () => {
    if (!myCode) return;
    try {
      await navigator.clipboard.writeText(myCode);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      // Clipboard may be restricted in non-HTTPS contexts
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = targetCode.trim().toUpperCase();
    if (!cleaned) return;
    onJoinByCode(cleaned);
  };

  return (
    <div
      data-testid="multiplayer-window"
      onPointerDown={(e) => e.stopPropagation()}
      onKeyDown={(e) => e.stopPropagation()}
      className="fixed top-36 sm:top-14 right-4 z-30 w-64 rounded-lg bg-zinc-950/95 border border-white/20 shadow-2xl text-white p-3.5 select-text"
    >
      <div className="flex items-center justify-between mb-2.5">
        <div className="flex items-center gap-2">
          <span
            className={`w-2 h-2 rounded-full ${
              wsStatus === 'online'
                ? inMatch
                  ? 'bg-emerald-400'
                  : 'bg-sky-400'
                : wsStatus === 'connecting'
                  ? 'bg-amber-400'
                  : 'bg-rose-500'
            }`}
          />
          <h2 className="text-xs font-bold uppercase tracking-wider text-zinc-100">
            Multiplayer
          </h2>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close multiplayer window"
          className="w-6 h-6 flex items-center justify-center rounded text-zinc-400 hover:text-white hover:bg-white/10 transition-colors cursor-pointer text-sm leading-none"
        >
          ×
        </button>
      </div>

      <div className="rounded bg-white/5 border border-white/10 px-2.5 py-2 mb-3">
        <div className="text-[10px] uppercase tracking-wider text-zinc-400 mb-1">
          Your Player Code
        </div>
        <div className="flex items-center justify-between gap-2">
          <span
            data-testid="mp-my-code"
            className="tabular-nums text-base font-bold tracking-widest text-sky-300"
          >
            {myCode || '-----'}
          </span>
          <button
            type="button"
            onClick={handleCopy}
            disabled={!myCode}
            className="px-2 py-1 text-[11px] font-semibold rounded bg-white/10 hover:bg-white/20 disabled:opacity-40 text-zinc-100 transition-colors cursor-pointer"
          >
            {copied ? 'Copied' : 'Copy'}
          </button>
        </div>
      </div>

      {inMatch ? (
        <div className="space-y-2.5">
          <div
            data-testid="mp-matched-status"
            className="rounded bg-emerald-500/15 border border-emerald-400/30 px-2.5 py-2"
          >
            <div className="text-[11px] font-semibold text-emerald-300 mb-1">
              Matched &amp; Synced
            </div>
            <div className="space-y-1">
              {opponents.map((opp) => (
                <div
                  key={opp.id}
                  className="flex items-center justify-between text-xs tabular-nums"
                >
                  <span className="flex items-center gap-1.5 text-zinc-100">
                    <span
                      className="inline-block w-2.5 h-2.5 rounded-full"
                      style={{
                        backgroundColor: `#${opp.colorHex.toString(16).padStart(6, '0')}`,
                      }}
                    />
                    {opp.code}
                  </span>
                  <span className="text-zinc-300">
                    {(opp.ballRadius * 2).toFixed(1)}u
                  </span>
                </div>
              ))}
            </div>
          </div>

          <button
            type="button"
            data-testid="mp-leave-btn"
            onClick={onLeaveMatch}
            className="w-full py-1.5 rounded bg-rose-600/85 hover:bg-rose-500 text-xs font-semibold text-white transition-colors cursor-pointer"
          >
            Leave Match
          </button>
        </div>
      ) : (
        <form onSubmit={handleSubmit} className="space-y-2">
          <label className="block text-[10px] uppercase tracking-wider text-zinc-400">
            Match by Player Code
          </label>
          <div className="flex items-center gap-1.5">
            <input
              type="text"
              data-testid="mp-code-input"
              value={targetCode}
              onChange={(e) => setTargetCode(e.target.value.toUpperCase())}
              placeholder="FRIEND CODE"
              maxLength={8}
              spellCheck={false}
              autoComplete="off"
              className="flex-1 min-w-0 px-2.5 py-1.5 rounded bg-black/70 border border-white/20 focus:border-sky-400 focus:outline-none tabular-nums text-xs tracking-wider text-white placeholder:text-zinc-500 uppercase"
            />
            <button
              type="submit"
              data-testid="mp-match-btn"
              disabled={wsStatus !== 'online' || targetCode.trim().length === 0}
              className="px-3 py-1.5 rounded bg-sky-600 hover:bg-sky-500 disabled:opacity-40 text-xs font-semibold text-white transition-colors cursor-pointer shrink-0"
            >
              Match
            </button>
          </div>
        </form>
      )}

      {errorMsg && (
        <div
          data-testid="mp-error"
          className="mt-2.5 text-[11px] text-rose-300 bg-rose-500/15 border border-rose-400/30 rounded px-2 py-1.5"
        >
          {errorMsg}
        </div>
      )}

      {noticeMsg && !errorMsg && (
        <div
          data-testid="mp-notice"
          className="mt-2.5 text-[11px] text-sky-200 bg-sky-500/15 border border-sky-400/30 rounded px-2 py-1.5"
        >
          {noticeMsg}
        </div>
      )}
    </div>
  );
}
