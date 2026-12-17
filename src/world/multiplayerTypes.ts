import type { Vec3 } from './terrainMath.ts';

export interface NetworkPlayerState {
  id: string;
  code: string;
  colorHex: number;
  alive: boolean;
  epoch: number;
  dir: Vec3;
  radius: number;
  ballRadius: number;
  velTan: Vec3;
  collectedOrbs: number;
  forwardTan: Vec3;
}

export interface CompactAISnapshot {
  id: number;
  a: number;
  dx: number;
  dy: number;
  dz: number;
  br: number;
  o: number;
}

export type ServerToClientMessage =
  | { type: 'welcome'; playerId: string; code: string }
  | { type: 'match:error'; message: string }
  | {
      type: 'match:start';
      roomId: string;
      matchSeq: number;
      elapsedTime: number;
      selfPlayerId: string;
      reason?: string;
      players: NetworkPlayerState[];
      orbs: Vec3[];
      ai: CompactAISnapshot[];
      destroyedObstacleIds: number[];
    }
  | {
      type: 'match:begin';
      roomId: string;
      matchSeq: number;
      elapsedTime: number;
    }
  | {
      type: 'room:state';
      matchSeq?: number;
      elapsedTime: number;
      players: NetworkPlayerState[];
      ai: CompactAISnapshot[];
    }
  | {
      type: 'orb:collected';
      index: number;
      newDir: Vec3;
      collectorPlayerId?: string;
      collectorBallRadius?: number;
      collectorOrbs?: number;
    }
  | {
      type: 'obstacle:smashed';
      ids: number[];
      impactDir: Vec3;
    }
  | {
      type: 'player:eaten';
      victimId: string;
      killerId: string;
      killerCode: string;
      newEpoch: number;
      respawnDir: Vec3;
      respawnForwardTan: Vec3;
    }
  | {
      type: 'meteor:spawn';
      id: number;
      targetDir: Vec3;
      startPos: Vec3;
      meteorRadius: number;
      fallDuration: number;
    }
  | {
      type: 'meteor:impact';
      id: number;
      targetDir: Vec3;
      meteorRadius: number;
      destroyedObstacleIds: number[];
    }
  | {
      type: 'match:ended';
      reason: string;
    };

export type ClientToServerMessage =
  | { type: 'match:join'; targetCode: string }
  | { type: 'match:ready'; roomId: string; matchSeq: number }
  | { type: 'match:leave' }
  | {
      type: 'player:state';
      epoch?: number;
      dir: Vec3;
      radius: number;
      velTan: Vec3;
      forwardTan: Vec3;
    }
  | { type: 'orb:collect'; indices: number[]; dir?: Vec3; radius?: number }
  | { type: 'obstacle:smash'; ids: number[]; impactDir: Vec3 };
