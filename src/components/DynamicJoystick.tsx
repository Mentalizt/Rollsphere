import { JOYSTICK_SIZE_PX } from '../world/constants';

export interface ActiveJoystickState {
  active: boolean;
  originX: number;
  originY: number;
  knobOffsetX: number;
  knobOffsetY: number;
}

interface DynamicJoystickProps {
  state: ActiveJoystickState;
}

/**
 * Floating 2x2 birim (64x64px at 32px = 1 birim) virtual joystick
 * rendered at the exact touch/click coordinates on the left half of the viewport.
 */
export function DynamicJoystick({ state }: DynamicJoystickProps) {
  if (!state.active) {
    return null;
  }

  const half = JOYSTICK_SIZE_PX / 2; // 32px
  const knobSize = 26;

  return (
    <div
      data-testid="joystick-overlay"
      aria-hidden="true"
      style={{
        width: `${JOYSTICK_SIZE_PX}px`,
        height: `${JOYSTICK_SIZE_PX}px`,
        transform: `translate3d(${state.originX - half}px, ${state.originY - half}px, 0)`,
      }}
      className="fixed left-0 top-0 z-20 pointer-events-none rounded-full border-2 border-white/75 bg-slate-900/35 shadow-[0_6px_20px_rgba(15,23,42,0.35)] flex items-center justify-center"
    >
      {/* Subtle crosshairs inside the 64x64px base */}
      <div className="absolute inset-x-2.5 h-px bg-white/20" />
      <div className="absolute inset-y-2.5 w-px bg-white/20" />

      {/* Movable thumb cap */}
      <div
        style={{
          width: `${knobSize}px`,
          height: `${knobSize}px`,
          transform: `translate3d(${state.knobOffsetX}px, ${state.knobOffsetY}px, 0)`,
        }}
        className="rounded-full bg-amber-400 border-2 border-white shadow-[0_2px_8px_rgba(0,0,0,0.4)]"
      />
    </div>
  );
}
