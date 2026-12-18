import type { WebSocket } from 'ws';
import {
  AI_BALL_COUNT,
  BALL_RADIUS_UNITS,
  ENERGY_ORB_COUNT,
  ENERGY_ORB_RADIUS,
  METEOR_FALL_DURATION_SEC,
  METEOR_INTERVAL_SEC,
  METEOR_START_TIME_SEC,
  ORB_BEAM_HEIGHT,
  PLANET_BASE_RADIUS,
  SERVER_TICK_INTERVAL_SEC,
} from '../world/constants.ts';
import type {
  ClientToServerMessage,
  CompactAISnapshot,
  NetworkPlayerState,
  ServerToClientMessage,
} from '../world/multiplayerTypes.ts';
import {
  applyCollisionDiameterLoss,
  applyOrbGrowth,
  canAbsorbBall,
  computeAIFleeRadius,
  computeAIHuntRadius,
  computeAISmartSteer,
  computeBallAccelMultiplier,
  computeBallMaxSpeed,
  computeMeteorSkyStartPos,
  computeOrbMinRespawnDist,
  crossVec3,
  dotVec3,
  evaluateComparableRivalIntent,
  halveBallDiameter,
  normalizeVec3,
  parallelTransport,
  pickSafeMeteorTargetDir,
  resolveBallPairInteraction,
  resolveObstacleCollisions,
  SpatialColliderGrid,
  terrainRadiusAt,
} from '../world/terrainMath.ts';
import type { CompetingBall, ObstacleCollider, Vec3 } from '../world/terrainMath.ts';
import { generateWorldCollidersOnly } from '../world/worldColliders.ts';

const CODE_ALPHABET = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';
const PLAYER_COLORS = [0x38bdf8, 0xf97316, 0xa855f7, 0x22c55e, 0xfacc15, 0xf43f5e];

interface ServerAIAgent extends CompetingBall {
  baseSpeed: number;
  fwdTan: Vec3;
  targetOrbIdx: number;
  blacklistOrbIdx: number;
  blacklistTimer: number;
  avoidBias: 1 | -1;
  escapeTimer: number;
  progressTimer: number;
  checkDir: Vec3;
}

export interface ConnectedClient {
  id: string;
  code: string;
  ws: WebSocket;
  roomId: string | null;
}

export interface ServerActiveMeteor {
  id: number;
  targetDir: Vec3;
  meteorRadius: number;
  age: number;
  fallDuration: number;
}

export interface RoomSession {
  id: string;
  matchSeq: number;
  phase: 'loading' | 'playing';
  awaitingFirstMove: boolean;
  readyPlayerIds: Set<string>;
  elapsedTime: number;
  colliders: ObstacleCollider[];
  colliderGrid: SpatialColliderGrid;
  destroyedObstacleIds: Set<number>;
  orbs: { dir: Vec3; groundR: number; lastCollectedAt: number }[];
  aiAgents: ServerAIAgent[];
  players: Map<string, NetworkPlayerState>;
  pairChipTimes: Map<number, number>;
  meteors: ServerActiveMeteor[];
  nextMeteorAt: number;
  meteorSeq: number;
  stepCounter: number;
  lastBroadcastAt: number;
}

export function generatePlayerCode(existingCodes: Set<string>): string {
  for (let attempt = 0; attempt < 64; attempt++) {
    let code = '';
    for (let i = 0; i < 5; i++) {
      code += CODE_ALPHABET[Math.floor(Math.random() * CODE_ALPHABET.length)];
    }
    if (!existingCodes.has(code)) {
      return code;
    }
  }
  return `P${Date.now().toString(36).slice(-4).toUpperCase()}`;
}

export function findClearRandomSpawn(
  grid: SpatialColliderGrid,
  avoidDirs: Vec3[] = [],
  minAvoidChord = 48,
): { dir: Vec3; forwardTan: Vec3; groundR: number } {
  const nearby: ObstacleCollider[] = [];
  for (let tries = 0; tries < 90; tries++) {
    const u = Math.random() * 2 - 1;
    const theta = Math.random() * Math.PI * 2;
    const s = Math.sqrt(1 - u * u);
    const dir: Vec3 = { x: Math.cos(theta) * s, y: u, z: Math.sin(theta) * s };
    const groundR = terrainRadiusAt(dir.x, dir.y, dir.z);

    let tooClose = false;
    for (let i = 0; i < avoidDirs.length; i++) {
      const av = avoidDirs[i];
      const chord = Math.hypot(dir.x - av.x, dir.y - av.y, dir.z - av.z) * groundR;
      if (chord < minAvoidChord) {
        tooClose = true;
        break;
      }
    }
    if (tooClose) continue;

    grid.queryNearby(dir, nearby, 1);
    let blocked = false;
    for (let i = 0; i < nearby.length; i++) {
      const obs = nearby[i];
      if (obs.destroyed || obs.kind === 'plant') continue;
      const d = Math.hypot(
        dir.x * groundR - obs.dir.x * groundR,
        dir.y * groundR - obs.dir.y * groundR,
        dir.z * groundR - obs.dir.z * groundR,
      );
      if (d < obs.radius + BALL_RADIUS_UNITS + 3.5) {
        blocked = true;
        break;
      }
    }
    if (!blocked) {
      const ref: Vec3 = Math.abs(dir.y) < 0.9 ? { x: 0, y: 1, z: 0 } : { x: 1, y: 0, z: 0 };
      const right = normalizeVec3(crossVec3(ref, dir));
      const forwardTan = normalizeVec3(crossVec3(dir, right));
      return { dir, forwardTan, groundR };
    }
  }

  const fallbackDir: Vec3 = normalizeVec3({
    x: Math.random() * 2 - 1,
    y: Math.random() * 2 - 1,
    z: Math.random() * 2 - 1,
  });
  const ref: Vec3 = Math.abs(fallbackDir.y) < 0.9 ? { x: 0, y: 1, z: 0 } : { x: 1, y: 0, z: 0 };
  const forwardTan = normalizeVec3(crossVec3(ref, fallbackDir));
  return {
    dir: fallbackDir,
    forwardTan,
    groundR: terrainRadiusAt(fallbackDir.x, fallbackDir.y, fallbackDir.z),
  };
}

function findRandomOrbDirForRoom(
  grid: SpatialColliderGrid,
  avoidDir: Vec3 | null,
  minAvoidDist: number,
): { dir: Vec3; groundR: number } {
  const nearby: ObstacleCollider[] = [];
  for (let tries = 0; tries < 36; tries++) {
    const u = Math.random() * 2 - 1;
    const theta = Math.random() * Math.PI * 2;
    const s = Math.sqrt(1 - u * u);
    const dir: Vec3 = { x: Math.cos(theta) * s, y: u, z: Math.sin(theta) * s };
    const groundR = terrainRadiusAt(dir.x, dir.y, dir.z);
    if (avoidDir && minAvoidDist > 0) {
      const dist = Math.hypot(dir.x - avoidDir.x, dir.y - avoidDir.y, dir.z - avoidDir.z) * groundR;
      if (dist < minAvoidDist) continue;
    }
    grid.queryNearby(dir, nearby, 1);
    let clear = true;
    for (let i = 0; i < nearby.length; i++) {
      const obs = nearby[i];
      if (obs.destroyed || obs.kind === 'plant') continue;
      const d = Math.hypot(
        dir.x * groundR - obs.dir.x * groundR,
        dir.y * groundR - obs.dir.y * groundR,
        dir.z * groundR - obs.dir.z * groundR,
      );
      if (d < obs.radius + ENERGY_ORB_RADIUS + 1.5) {
        clear = false;
        break;
      }
    }
    if (clear) {
      return { dir, groundR };
    }
  }
  const u = Math.random() * 2 - 1;
  const theta = Math.random() * Math.PI * 2;
  const s = Math.sqrt(1 - u * u);
  const dir: Vec3 = { x: Math.cos(theta) * s, y: u, z: Math.sin(theta) * s };
  return { dir, groundR: terrainRadiusAt(dir.x, dir.y, dir.z) };
}

export class MultiplayerCoordinator {
  private readonly baseColliders: ObstacleCollider[];
  private readonly clientsById = new Map<string, ConnectedClient>();
  private readonly clientByCode = new Map<string, ConnectedClient>();
  private readonly rooms = new Map<string, RoomSession>();
  private readonly tickTimer: ReturnType<typeof setInterval>;
  private clientSeq = 1;
  private roomSeq = 1;

  constructor(startLoop = true) {
    this.baseColliders = generateWorldCollidersOnly();
    if (startLoop) {
      this.tickTimer = setInterval(
        () => this.tickRooms(SERVER_TICK_INTERVAL_SEC),
        SERVER_TICK_INTERVAL_SEC * 1000,
      );
    } else {
      this.tickTimer = setInterval(() => {}, 60000);
      clearInterval(this.tickTimer);
    }
  }

  public dispose(): void {
    clearInterval(this.tickTimer);
  }

  public registerClient(ws: WebSocket): ConnectedClient {
    const existingCodes = new Set(this.clientByCode.keys());
    const code = generatePlayerCode(existingCodes);
    const id = `p_${this.clientSeq++}`;
    const client: ConnectedClient = { id, code, ws, roomId: null };
    this.clientsById.set(id, client);
    this.clientByCode.set(code, client);
    this.sendToClient(client, { type: 'welcome', playerId: id, code });
    return client;
  }

  public handleDisconnect(clientId: string): void {
    const client = this.clientsById.get(clientId);
    if (!client) return;
    this.leaveRoom(client, 'Opponent disconnected');
    this.clientsById.delete(clientId);
    this.clientByCode.delete(client.code);
  }

  public handleMessage(clientId: string, rawData: string): void {
    const client = this.clientsById.get(clientId);
    if (!client) return;
    let msg: ClientToServerMessage;
    try {
      msg = JSON.parse(rawData) as ClientToServerMessage;
    } catch {
      return;
    }

    if (msg.type === 'match:join') {
      const normalized = msg.targetCode.trim().toUpperCase();
      this.matchPlayersByCode(client, normalized);
      return;
    }

    if (msg.type === 'match:leave') {
      this.leaveRoom(client, 'Player left the match');
      return;
    }

    const room = client.roomId ? this.rooms.get(client.roomId) : undefined;
    if (!room) return;
    const pState = room.players.get(client.id);
    if (!pState) return;

    if (msg.type === 'match:ready') {
      if (msg.roomId !== room.id || msg.matchSeq !== room.matchSeq) return;
      if (room.phase !== 'loading') return;
      room.readyPlayerIds.add(client.id);
      if (room.readyPlayerIds.size >= room.players.size) {
        room.phase = 'playing';
        this.broadcastToRoom(room, {
          type: 'match:begin',
          roomId: room.id,
          matchSeq: room.matchSeq,
          elapsedTime: room.elapsedTime,
        });
      }
      return;
    }

    if (room.phase !== 'playing') return;

    if (msg.type === 'player:state') {
      if (!pState.alive) return;
      if (msg.epoch !== undefined && msg.epoch < pState.epoch) return;
      const nextDir = normalizeVec3(msg.dir);
      const velMag = Math.hypot(msg.velTan.x, msg.velTan.y, msg.velTan.z);
      if (room.awaitingFirstMove && (velMag > 0.05 || dotVec3(pState.dir, nextDir) < 0.999999)) {
        room.awaitingFirstMove = false;
      }
      pState.dir = nextDir;
      const groundR = terrainRadiusAt(pState.dir.x, pState.dir.y, pState.dir.z);
      pState.radius = Math.max(groundR + pState.ballRadius, msg.radius);
      pState.velTan = msg.velTan;
      pState.forwardTan = normalizeVec3(msg.forwardTan);
      return;
    }

    if (msg.type === 'orb:collect') {
      if (!pState.alive) return;
      let checkDir = pState.dir;
      let checkRadius = pState.radius;
      if (msg.dir) {
        const candDir = normalizeVec3(msg.dir);
        const driftDist =
          Math.hypot(
            candDir.x - pState.dir.x,
            candDir.y - pState.dir.y,
            candDir.z - pState.dir.z,
          ) * PLANET_BASE_RADIUS;
        if (driftDist <= 28) {
          checkDir = candDir;
          const gR = terrainRadiusAt(candDir.x, candDir.y, candDir.z);
          checkRadius = Math.max(gR + pState.ballRadius, msg.radius ?? gR + pState.ballRadius);
        }
      }

      for (let i = 0; i < msg.indices.length; i++) {
        const idx = msg.indices[i];
        const orb = room.orbs[idx];
        if (!orb) continue;
        // Idempotency guard against rapid duplicate client events
        if (room.elapsedTime - orb.lastCollectedAt < 0.12) continue;

        const ballX = checkDir.x * checkRadius;
        const ballY = checkDir.y * checkRadius;
        const ballZ = checkDir.z * checkRadius;
        const orbBaseR = orb.groundR + ENERGY_ORB_RADIUS + 0.36;
        const ox = orb.dir.x * orbBaseR;
        const oy = orb.dir.y * orbBaseR;
        const oz = orb.dir.z * orbBaseR;
        const wx = ballX - ox;
        const wy = ballY - oy;
        const wz = ballZ - oz;
        const t = Math.max(
          0,
          Math.min(ORB_BEAM_HEIGHT, wx * orb.dir.x + wy * orb.dir.y + wz * orb.dir.z),
        );
        const cx = ox + orb.dir.x * t;
        const cy = oy + orb.dir.y * t;
        const cz = oz + orb.dir.z * t;
        const dist = Math.hypot(ballX - cx, ballY - cy, ballZ - cz);
        const maxReach = pState.ballRadius + 7.5;
        if (dist > maxReach) continue;

        orb.lastCollectedAt = room.elapsedTime;
        pState.collectedOrbs += 1;
        pState.ballRadius = applyOrbGrowth(pState.ballRadius, 1);
        const minRespawn = computeOrbMinRespawnDist(pState.ballRadius);
        const nextOrb = findRandomOrbDirForRoom(room.colliderGrid, checkDir, minRespawn);
        orb.dir = nextOrb.dir;
        orb.groundR = nextOrb.groundR;

        this.broadcastToRoom(room, {
          type: 'orb:collected',
          index: idx,
          newDir: orb.dir,
          collectorPlayerId: pState.id,
          collectorBallRadius: pState.ballRadius,
          collectorOrbs: pState.collectedOrbs,
        });
      }
      return;
    }

    if (msg.type === 'obstacle:smash') {
      const newlySmashed: number[] = [];
      for (let i = 0; i < msg.ids.length; i++) {
        const id = msg.ids[i];
        if (!room.destroyedObstacleIds.has(id)) {
          room.destroyedObstacleIds.add(id);
          newlySmashed.push(id);
          const col = room.colliders[id - 1];
          if (col && col.id === id) {
            col.destroyed = true;
          }
        }
      }
      if (newlySmashed.length > 0) {
        this.broadcastToRoom(
          room,
          {
            type: 'obstacle:smashed',
            ids: newlySmashed,
            impactDir: msg.impactDir,
          },
          client.id,
        );
      }
    }
  }

  public matchPlayersByCode(
    requester: ConnectedClient,
    targetCode: string,
  ): { ok: boolean; error?: string; roomId?: string } {
    if (!targetCode) {
      this.sendToClient(requester, { type: 'match:error', message: 'Enter a player code.' });
      return { ok: false, error: 'Enter a player code.' };
    }
    if (targetCode === requester.code) {
      this.sendToClient(requester, {
        type: 'match:error',
        message: 'Cannot match with your own code.',
      });
      return { ok: false, error: 'Cannot match with your own code.' };
    }
    const target = this.clientByCode.get(targetCode);
    if (!target) {
      this.sendToClient(requester, {
        type: 'match:error',
        message: 'Player code not found or offline.',
      });
      return { ok: false, error: 'Player code not found or offline.' };
    }

    // Collect participants (supports matching into an active room or forming a new 2-player match)
    const participants: ConnectedClient[] = [];
    if (target.roomId) {
      const targetRoom = this.rooms.get(target.roomId);
      if (targetRoom) {
        for (const pid of targetRoom.players.keys()) {
          const c = this.clientsById.get(pid);
          if (c && c.id !== requester.id) participants.push(c);
        }
      }
    }
    if (participants.length === 0) {
      participants.push(target);
    }
    if (requester.roomId && requester.roomId !== target.roomId) {
      this.leaveRoom(requester, 'Player joined another match');
    }
    if (target.roomId) {
      this.rooms.delete(target.roomId);
    }
    participants.push(requester);

    // Reset world cleanly for the matched session & place players at random clear locations
    const room = this.createResetRoom(participants);
    this.rooms.set(room.id, room);

    const playerList = Array.from(room.players.values());
    const orbDirs = room.orbs.map((o) => o.dir);
    const compactAI = this.buildCompactAI(room);

    for (const participant of participants) {
      participant.roomId = room.id;
      this.sendToClient(participant, {
        type: 'match:start',
        roomId: room.id,
        matchSeq: room.matchSeq,
        elapsedTime: 0,
        selfPlayerId: participant.id,
        players: playerList,
        orbs: orbDirs,
        ai: compactAI,
        destroyedObstacleIds: [],
      });
    }

    return { ok: true, roomId: room.id };
  }

  public getRoom(roomId: string): RoomSession | undefined {
    return this.rooms.get(roomId);
  }

  private leaveRoom(client: ConnectedClient, reason: string): void {
    if (!client.roomId) return;
    const room = this.rooms.get(client.roomId);
    client.roomId = null;
    if (!room) return;
    room.players.delete(client.id);

    if (room.players.size < 2) {
      for (const remainingId of room.players.keys()) {
        const rem = this.clientsById.get(remainingId);
        if (rem) {
          rem.roomId = null;
          this.sendToClient(rem, { type: 'match:ended', reason });
        }
      }
      this.rooms.delete(room.id);
    }
  }

  private createResetRoom(participants: ConnectedClient[]): RoomSession {
    const roomColliders: ObstacleCollider[] = this.baseColliders.map((c) => ({
      ...c,
      destroyed: false,
    }));
    const grid = new SpatialColliderGrid(roomColliders);

    const orbs: { dir: Vec3; groundR: number; lastCollectedAt: number }[] = [];
    for (let i = 0; i < ENERGY_ORB_COUNT; i++) {
      const o = findRandomOrbDirForRoom(grid, null, 0);
      orbs.push({ dir: o.dir, groundR: o.groundR, lastCollectedAt: -10 });
    }

    const aiAgents: ServerAIAgent[] = [];
    for (let i = 0; i < AI_BALL_COUNT; i++) {
      const spawn = findClearRandomSpawn(grid);
      const individualSpeed = 16.0 + Math.random() * 6.5;
      aiAgents.push({
        id: i + 1,
        alive: true,
        dir: spawn.dir,
        radius: spawn.groundR + BALL_RADIUS_UNITS,
        ballRadius: BALL_RADIUS_UNITS,
        velTan: { x: 0, y: 0, z: 0 },
        collectedOrbs: 0,
        baseSpeed: individualSpeed,
        fwdTan: spawn.forwardTan,
        targetOrbIdx: i % ENERGY_ORB_COUNT,
        blacklistOrbIdx: -1,
        blacklistTimer: 0,
        avoidBias: i % 2 === 0 ? 1 : -1,
        escapeTimer: 0,
        progressTimer: 0,
        checkDir: { ...spawn.dir },
      });
    }

    const players = new Map<string, NetworkPlayerState>();
    const usedSpawns: Vec3[] = [];
    for (let i = 0; i < participants.length; i++) {
      const p = participants[i];
      const spawn = findClearRandomSpawn(grid, usedSpawns, 85);
      usedSpawns.push(spawn.dir);
      players.set(p.id, {
        id: p.id,
        code: p.code,
        colorHex: PLAYER_COLORS[i % PLAYER_COLORS.length],
        alive: true,
        epoch: 0,
        dir: spawn.dir,
        radius: spawn.groundR + BALL_RADIUS_UNITS,
        ballRadius: BALL_RADIUS_UNITS,
        velTan: { x: 0, y: 0, z: 0 },
        collectedOrbs: 0,
        forwardTan: spawn.forwardTan,
      });
    }

    return {
      id: `room_${this.roomSeq++}`,
      matchSeq: 1,
      phase: 'loading',
      awaitingFirstMove: true,
      readyPlayerIds: new Set<string>(),
      elapsedTime: 0,
      colliders: roomColliders,
      colliderGrid: grid,
      destroyedObstacleIds: new Set<number>(),
      orbs,
      aiAgents,
      players,
      pairChipTimes: new Map<number, number>(),
      meteors: [],
      nextMeteorAt: METEOR_START_TIME_SEC,
      meteorSeq: 1,
      stepCounter: 0,
      lastBroadcastAt: 0,
    };
  }

  private resetRoomForRestart(room: RoomSession, reason: string): void {
    for (let i = 0; i < room.colliders.length; i++) {
      room.colliders[i].destroyed = false;
    }
    room.destroyedObstacleIds.clear();
    room.pairChipTimes.clear();
    room.meteors.length = 0;
    room.elapsedTime = 0;
    room.nextMeteorAt = METEOR_START_TIME_SEC;
    room.meteorSeq = 1;
    room.stepCounter = 0;
    room.lastBroadcastAt = 0;
    room.matchSeq += 1;
    room.phase = 'loading';
    room.awaitingFirstMove = true;
    room.readyPlayerIds.clear();

    room.orbs.length = 0;
    for (let i = 0; i < ENERGY_ORB_COUNT; i++) {
      const o = findRandomOrbDirForRoom(room.colliderGrid, null, 0);
      room.orbs.push({ dir: o.dir, groundR: o.groundR, lastCollectedAt: -10 });
    }

    room.aiAgents.length = 0;
    for (let i = 0; i < AI_BALL_COUNT; i++) {
      const spawn = findClearRandomSpawn(room.colliderGrid);
      const individualSpeed = 16.0 + Math.random() * 6.5;
      room.aiAgents.push({
        id: i + 1,
        alive: true,
        dir: spawn.dir,
        radius: spawn.groundR + BALL_RADIUS_UNITS,
        ballRadius: BALL_RADIUS_UNITS,
        velTan: { x: 0, y: 0, z: 0 },
        collectedOrbs: 0,
        baseSpeed: individualSpeed,
        fwdTan: spawn.forwardTan,
        targetOrbIdx: i % ENERGY_ORB_COUNT,
        blacklistOrbIdx: -1,
        blacklistTimer: 0,
        avoidBias: i % 2 === 0 ? 1 : -1,
        escapeTimer: 0,
        progressTimer: 0,
        checkDir: { ...spawn.dir },
      });
    }

    const usedSpawns: Vec3[] = [];
    for (const p of room.players.values()) {
      const spawn = findClearRandomSpawn(room.colliderGrid, usedSpawns, 85);
      usedSpawns.push(spawn.dir);
      p.alive = true;
      p.epoch += 1;
      p.dir = spawn.dir;
      p.radius = spawn.groundR + BALL_RADIUS_UNITS;
      p.ballRadius = BALL_RADIUS_UNITS;
      p.velTan = { x: 0, y: 0, z: 0 };
      p.collectedOrbs = 0;
      p.forwardTan = spawn.forwardTan;
    }

    const playerList = Array.from(room.players.values());
    const orbDirs = room.orbs.map((o) => o.dir);
    const compactAI = this.buildCompactAI(room);

    for (const pid of room.players.keys()) {
      const c = this.clientsById.get(pid);
      if (c && c.ws.readyState === 1) {
        this.sendToClient(c, {
          type: 'match:start',
          roomId: room.id,
          matchSeq: room.matchSeq,
          elapsedTime: 0,
          selfPlayerId: pid,
          reason,
          players: playerList,
          orbs: orbDirs,
          ai: compactAI,
          destroyedObstacleIds: [],
        });
      }
    }
  }

  public tickRooms(dt: number): void {
    const subSteps = Math.max(1, Math.ceil(dt / 0.025));
    const subDt = dt / subSteps;
    for (const room of this.rooms.values()) {
      if (room.phase !== 'playing') continue;
      if (room.awaitingFirstMove) {
        this.broadcastToRoom(room, {
          type: 'room:state',
          matchSeq: room.matchSeq,
          elapsedTime: room.elapsedTime,
          players: Array.from(room.players.values()),
          ai: this.buildCompactAI(room),
        });
        continue;
      }
      for (let s = 0; s < subSteps; s++) {
        room.elapsedTime += subDt;
        room.stepCounter++;
        this.stepRoomSimulation(room, subDt);
        if (room.phase !== 'playing') break;
      }
      if (room.phase !== 'playing') continue;
      this.broadcastToRoom(room, {
        type: 'room:state',
        matchSeq: room.matchSeq,
        elapsedTime: room.elapsedTime,
        players: Array.from(room.players.values()),
        ai: this.buildCompactAI(room),
      });
    }
  }

  private stepRoomSimulation(room: RoomSession, dt: number): void {
    const claimed = new Int16Array(ENERGY_ORB_COUNT);
    const nearby: ObstacleCollider[] = [];
    const smashedIds: number[] = [];
    const playerArr = Array.from(room.players.values());

    // 1. Step 50 server-authoritative AI balls
    for (let i = 0; i < room.aiAgents.length; i++) {
      const ai = room.aiAgents[i];
      if (!ai.alive) continue;

      if (ai.blacklistTimer > 0) {
        ai.blacklistTimer -= dt;
        if (ai.blacklistTimer <= 0) ai.blacklistOrbIdx = -1;
      }

      const aiMaxSpeed = computeBallMaxSpeed(ai.ballRadius, ai.collectedOrbs, ai.baseSpeed);

      ai.progressTimer += dt;
      if (ai.progressTimer >= 0.65) {
        const chordMoved =
          Math.hypot(ai.dir.x - ai.checkDir.x, ai.dir.y - ai.checkDir.y, ai.dir.z - ai.checkDir.z) *
          PLANET_BASE_RADIUS;
        if (chordMoved < Math.max(1.2, aiMaxSpeed * 0.14)) {
          ai.escapeTimer = 0.75;
          ai.avoidBias = ai.avoidBias === 1 ? -1 : 1;
          ai.blacklistOrbIdx = ai.targetOrbIdx;
          ai.blacklistTimer = 3.2;
        }
        ai.checkDir = { ...ai.dir };
        ai.progressTimer = 0;
      }

      let hasPredator = false;
      let fleeX = 0;
      let fleeY = 0;
      let fleeZ = 0;
      let hasBumpDanger = false;
      let bumpFleeX = 0;
      let bumpFleeY = 0;
      let bumpFleeZ = 0;
      let bullyScore = -Infinity;
      let bullyDir: Vec3 | null = null;
      const bullyRadius = 20 + ai.ballRadius * 4.5;
      const bullyMinDot = Math.cos(Math.min(Math.PI * 0.75, bullyRadius / PLANET_BASE_RADIUS));

      for (let m = 0; m < room.meteors.length; m++) {
        const mt = room.meteors[m];
        const threatR = mt.meteorRadius + ai.ballRadius + 26;
        const threatMinDot = Math.cos(Math.min(Math.PI * 0.85, threatR / PLANET_BASE_RADIUS));
        const md = dotVec3(ai.dir, mt.targetDir);
        if (md > threatMinDot) {
          hasPredator = true;
          const mdp = dotVec3(mt.targetDir, ai.dir);
          const toward = normalizeVec3({
            x: mt.targetDir.x - mdp * ai.dir.x,
            y: mt.targetDir.y - mdp * ai.dir.y,
            z: mt.targetDir.z - mdp * ai.dir.z,
          });
          const urgency = 1.4 / Math.max(0.0012, 1 - md);
          fleeX -= toward.x * urgency;
          fleeY -= toward.y * urgency;
          fleeZ -= toward.z * urgency;
        }
      }

      const huntRadius = computeAIHuntRadius(ai.ballRadius);
      const huntMinDot = Math.cos(Math.min(Math.PI * 0.85, huntRadius / PLANET_BASE_RADIUS));
      let bestPreyScore = -Infinity;
      let preyDir: Vec3 | null = null;

      // Check real players as predators / prey / comparable bump rivals
      for (let pIdx = 0; pIdx < playerArr.length; pIdx++) {
        const pl = playerArr[pIdx];
        if (!pl.alive) continue;
        const d = dotVec3(ai.dir, pl.dir);
        if (canAbsorbBall(pl.ballRadius, ai.ballRadius)) {
          const fleeR = computeAIFleeRadius(ai.ballRadius, pl.ballRadius);
          const fleeMinDot = Math.cos(Math.min(Math.PI * 0.85, fleeR / PLANET_BASE_RADIUS));
          if (d > fleeMinDot) {
            hasPredator = true;
            const dp = dotVec3(pl.dir, ai.dir);
            const away = normalizeVec3({
              x: pl.dir.x - dp * ai.dir.x,
              y: pl.dir.y - dp * ai.dir.y,
              z: pl.dir.z - dp * ai.dir.z,
            });
            const urgency = 1 / Math.max(0.0015, 1 - d);
            fleeX -= away.x * urgency;
            fleeY -= away.y * urgency;
            fleeZ -= away.z * urgency;
          }
        } else if (canAbsorbBall(ai.ballRadius, pl.ballRadius) && d > huntMinDot) {
          const score = d + Math.min(0.02, pl.collectedOrbs * 0.0005);
          if (score > bestPreyScore) {
            bestPreyScore = score;
            preyDir = pl.dir;
          }
        } else {
          const intent = evaluateComparableRivalIntent(ai.ballRadius, pl.ballRadius);
          if (intent === 'avoid') {
            const avoidR = 14 + ai.ballRadius * 2.2 + pl.ballRadius * 2.2;
            const avoidMinDot = Math.cos(Math.min(Math.PI * 0.75, avoidR / PLANET_BASE_RADIUS));
            if (d > avoidMinDot) {
              hasBumpDanger = true;
              const dp = dotVec3(pl.dir, ai.dir);
              const away = normalizeVec3({
                x: pl.dir.x - dp * ai.dir.x,
                y: pl.dir.y - dp * ai.dir.y,
                z: pl.dir.z - dp * ai.dir.z,
              });
              const urg = 0.8 / Math.max(0.0018, 1 - d);
              bumpFleeX -= away.x * urg;
              bumpFleeY -= away.y * urg;
              bumpFleeZ -= away.z * urg;
            }
          } else if (intent === 'bully' && d > bullyMinDot && d > bullyScore) {
            bullyScore = d;
            bullyDir = pl.dir;
          }
        }
      }

      // Check other AI balls
      for (let j = 0; j < room.aiAgents.length; j++) {
        if (j === i) continue;
        const other = room.aiAgents[j];
        if (!other.alive) continue;
        const d = dotVec3(ai.dir, other.dir);
        if (canAbsorbBall(other.ballRadius, ai.ballRadius)) {
          const fleeR = computeAIFleeRadius(ai.ballRadius, other.ballRadius);
          const fleeMinDot = Math.cos(Math.min(Math.PI * 0.85, fleeR / PLANET_BASE_RADIUS));
          if (d > fleeMinDot) {
            hasPredator = true;
            const dp = dotVec3(other.dir, ai.dir);
            const away = normalizeVec3({
              x: other.dir.x - dp * ai.dir.x,
              y: other.dir.y - dp * ai.dir.y,
              z: other.dir.z - dp * ai.dir.z,
            });
            const urgency = 1 / Math.max(0.0015, 1 - d);
            fleeX -= away.x * urgency;
            fleeY -= away.y * urgency;
            fleeZ -= away.z * urgency;
          }
        } else if (canAbsorbBall(ai.ballRadius, other.ballRadius) && d > huntMinDot) {
          const score = d + Math.min(0.02, other.collectedOrbs * 0.0005);
          if (score > bestPreyScore) {
            bestPreyScore = score;
            preyDir = other.dir;
          }
        } else {
          const intent = evaluateComparableRivalIntent(ai.ballRadius, other.ballRadius);
          if (intent === 'avoid') {
            const avoidR = 14 + ai.ballRadius * 2.2 + other.ballRadius * 2.2;
            const avoidMinDot = Math.cos(Math.min(Math.PI * 0.75, avoidR / PLANET_BASE_RADIUS));
            if (d > avoidMinDot) {
              hasBumpDanger = true;
              const dp = dotVec3(other.dir, ai.dir);
              const away = normalizeVec3({
                x: other.dir.x - dp * ai.dir.x,
                y: other.dir.y - dp * ai.dir.y,
                z: other.dir.z - dp * ai.dir.z,
              });
              const urg = 0.8 / Math.max(0.0018, 1 - d);
              bumpFleeX -= away.x * urg;
              bumpFleeY -= away.y * urg;
              bumpFleeZ -= away.z * urg;
            }
          } else if (intent === 'bully' && d > bullyMinDot && d > bullyScore) {
            bullyScore = d;
            bullyDir = other.dir;
          }
        }
      }

      let goalTan: Vec3;
      if (ai.escapeTimer > 0) {
        ai.escapeTimer -= dt;
        const side = normalizeVec3(crossVec3(ai.dir, ai.fwdTan));
        goalTan = normalizeVec3({
          x: -ai.fwdTan.x * 0.35 + side.x * ai.avoidBias * 0.95,
          y: -ai.fwdTan.y * 0.35 + side.y * ai.avoidBias * 0.95,
          z: -ai.fwdTan.z * 0.35 + side.z * ai.avoidBias * 0.95,
        });
      } else if (hasPredator && Math.hypot(fleeX, fleeY, fleeZ) > 1e-5) {
        const radDot = fleeX * ai.dir.x + fleeY * ai.dir.y + fleeZ * ai.dir.z;
        goalTan = normalizeVec3({
          x: fleeX - radDot * ai.dir.x,
          y: fleeY - radDot * ai.dir.y,
          z: fleeZ - radDot * ai.dir.z,
        });
      } else if (preyDir) {
        const dp = dotVec3(preyDir, ai.dir);
        goalTan = normalizeVec3({
          x: preyDir.x - dp * ai.dir.x,
          y: preyDir.y - dp * ai.dir.y,
          z: preyDir.z - dp * ai.dir.z,
        });
      } else if (hasBumpDanger && Math.hypot(bumpFleeX, bumpFleeY, bumpFleeZ) > 1e-5) {
        const radDot = bumpFleeX * ai.dir.x + bumpFleeY * ai.dir.y + bumpFleeZ * ai.dir.z;
        goalTan = normalizeVec3({
          x: bumpFleeX - radDot * ai.dir.x,
          y: bumpFleeY - radDot * ai.dir.y,
          z: bumpFleeZ - radDot * ai.dir.z,
        });
      } else if (bullyDir) {
        const dp = dotVec3(bullyDir, ai.dir);
        goalTan = normalizeVec3({
          x: bullyDir.x - dp * ai.dir.x,
          y: bullyDir.y - dp * ai.dir.y,
          z: bullyDir.z - dp * ai.dir.z,
        });
      } else {
        let bestIdx = ai.targetOrbIdx;
        if (
          bestIdx < 0 ||
          bestIdx >= room.orbs.length ||
          bestIdx === ai.blacklistOrbIdx ||
          (room.stepCounter + i) % 5 === 0
        ) {
          let bestScore = -Infinity;
          for (let k = 0; k < room.orbs.length; k++) {
            if (k === ai.blacklistOrbIdx) continue;
            const od = room.orbs[k].dir;
            const d = ai.dir.x * od.x + ai.dir.y * od.y + ai.dir.z * od.z;
            const claims = claimed[k];
            const score = d - (d > 0.9994 ? 0 : claims * 0.0032);
            if (score > bestScore) {
              bestScore = score;
              bestIdx = k;
            }
          }
          ai.targetOrbIdx = bestIdx;
        }
        claimed[bestIdx]++;
        const od = room.orbs[bestIdx].dir;
        const dp = dotVec3(od, ai.dir);
        goalTan = normalizeVec3({
          x: od.x - dp * ai.dir.x,
          y: od.y - dp * ai.dir.y,
          z: od.z - dp * ai.dir.z,
        });
      }

      const effMaxSpeed = hasPredator ? aiMaxSpeed * 0.94 : aiMaxSpeed;
      const intercept = normalizeVec3({
        x: goalTan.x * effMaxSpeed - ai.velTan.x * 0.38,
        y: goalTan.y * effMaxSpeed - ai.velTan.y * 0.38,
        z: goalTan.z * effMaxSpeed - ai.velTan.z * 0.38,
      });

      const ring = Math.min(4, Math.max(1, Math.ceil((ai.ballRadius + 42) / 56)));
      room.colliderGrid.queryNearby(ai.dir, nearby, ring);
      const steerDir = computeAISmartSteer(
        ai.dir,
        ai.radius - ai.ballRadius,
        ai.ballRadius,
        ai.velTan,
        intercept,
        nearby,
        ai.avoidBias,
      );
      const aiAccel = effMaxSpeed * 2.8 * computeBallAccelMultiplier(ai.ballRadius);
      let vx = ai.velTan.x + steerDir.x * aiAccel * dt;
      let vy = ai.velTan.y + steerDir.y * aiAccel * dt;
      let vz = ai.velTan.z + steerDir.z * aiAccel * dt;
      const damp = Math.exp(-2.35 * dt);
      vx *= damp;
      vy *= damp;
      vz *= damp;
      const sp = Math.hypot(vx, vy, vz);
      if (sp > effMaxSpeed) {
        const s = effMaxSpeed / sp;
        vx *= s;
        vy *= s;
        vz *= s;
      }

      const oldDir = ai.dir;
      const curR = Math.max(PLANET_BASE_RADIUS, ai.radius);
      const arcDist = Math.hypot(vx * dt, vy * dt, vz * dt);
      let newDir = oldDir;
      let newVelTan: Vec3 = { x: vx, y: vy, z: vz };
      if (arcDist > 1e-6) {
        newDir = normalizeVec3({
          x: oldDir.x * curR + vx * dt,
          y: oldDir.y * curR + vy * dt,
          z: oldDir.z * curR + vz * dt,
        });
        const vLen = Math.hypot(vx, vy, vz);
        if (vLen > 1e-6) {
          const tv = parallelTransport({ x: vx / vLen, y: vy / vLen, z: vz / vLen }, oldDir, newDir);
          newVelTan = { x: tv.x * vLen, y: tv.y * vLen, z: tv.z * vLen };
        }
        ai.fwdTan = parallelTransport(ai.fwdTan, oldDir, newDir);
      }

      if (nearby.length > 0) {
        smashedIds.length = 0;
        const colRes = resolveObstacleCollisions(newDir, curR, ai.ballRadius, newVelTan, nearby, smashedIds);
        newDir = colRes.dir;
        newVelTan = colRes.velTan;
        if (smashedIds.length > 0) {
          const freshIds: number[] = [];
          for (let s = 0; s < smashedIds.length; s++) {
            if (!room.destroyedObstacleIds.has(smashedIds[s])) {
              room.destroyedObstacleIds.add(smashedIds[s]);
              freshIds.push(smashedIds[s]);
            }
          }
          if (freshIds.length > 0) {
            this.broadcastToRoom(room, {
              type: 'obstacle:smashed',
              ids: freshIds,
              impactDir: newVelTan,
            });
          }
        }
      }

      ai.dir = newDir;
      ai.velTan = newVelTan;
      ai.radius = terrainRadiusAt(newDir.x, newDir.y, newDir.z) + ai.ballRadius;

      // AI orb collection synced to all room clients
      const touchDist = ai.ballRadius + 0.7;
      const touchSq = touchDist * touchDist;
      const bx = ai.dir.x * ai.radius;
      const by = ai.dir.y * ai.radius;
      const bz = ai.dir.z * ai.radius;
      const maxSin = (touchDist + 0.5) / Math.max(1, ai.radius);
      const minDot = maxSin < 0.98 ? Math.sqrt(Math.max(0, 1 - maxSin * maxSin)) : -1;

      for (let k = 0; k < room.orbs.length; k++) {
        const orb = room.orbs[k];
        if (minDot > -0.9 && dotVec3(ai.dir, orb.dir) < minDot) continue;
        const orbBaseR = orb.groundR + ENERGY_ORB_RADIUS + 0.36;
        const ox = orb.dir.x * orbBaseR;
        const oy = orb.dir.y * orbBaseR;
        const oz = orb.dir.z * orbBaseR;
        const t = Math.max(
          0,
          Math.min(
            ORB_BEAM_HEIGHT,
            (bx - ox) * orb.dir.x + (by - oy) * orb.dir.y + (bz - oz) * orb.dir.z,
          ),
        );
        const cx = ox + orb.dir.x * t;
        const cy = oy + orb.dir.y * t;
        const cz = oz + orb.dir.z * t;
        const dSq = (bx - cx) * (bx - cx) + (by - cy) * (by - cy) + (bz - cz) * (bz - cz);
        let effSq = touchSq;
        if (t > ai.ballRadius * 1.25) {
          const ut = Math.min(ai.ballRadius, 24) + 0.7;
          effSq = ut * ut;
        }
        if (dSq <= effSq) {
          ai.collectedOrbs += 1;
          ai.ballRadius = applyOrbGrowth(ai.ballRadius, 1);
          ai.radius = terrainRadiusAt(ai.dir.x, ai.dir.y, ai.dir.z) + ai.ballRadius;
          const nextOrb = findRandomOrbDirForRoom(
            room.colliderGrid,
            ai.dir,
            computeOrbMinRespawnDist(ai.ballRadius),
          );
          orb.dir = nextOrb.dir;
          orb.groundR = nextOrb.groundR;
          orb.lastCollectedAt = room.elapsedTime;
          this.broadcastToRoom(room, {
            type: 'orb:collected',
            index: k,
            newDir: orb.dir,
          });
        }
      }
    }

    // 2. AI vs AI collisions, 0.5s chip-down, & 2x predation
    for (let i = 0; i < room.aiAgents.length; i++) {
      const a = room.aiAgents[i];
      if (!a.alive) continue;
      for (let j = i + 1; j < room.aiAgents.length; j++) {
        const b = room.aiAgents[j];
        if (!b.alive) continue;
        const avgR = (a.radius + b.radius) * 0.5;
        const sep = a.ballRadius + b.ballRadius;
        const dot = dotVec3(a.dir, b.dir);
        if ((2 - 2 * dot) * avgR * avgR >= sep * sep) continue;
        const res = resolveBallPairInteraction(a, b);
        if (res.collided) {
          if (!res.absorbed) {
            applyCollisionDiameterLoss(a, b, room.elapsedTime, room.pairChipTimes);
          }
          a.radius = terrainRadiusAt(a.dir.x, a.dir.y, a.dir.z) + a.ballRadius;
          b.radius = terrainRadiusAt(b.dir.x, b.dir.y, b.dir.z) + b.ballRadius;
        }
      }
    }

    // 3. Player vs AI 2x predation & 0.5s collision chip-down
    for (let pIdx = 0; pIdx < playerArr.length; pIdx++) {
      const pl = playerArr[pIdx];
      if (!pl.alive) continue;
      const pComp: CompetingBall = {
        id: 1000 + pIdx,
        alive: true,
        dir: { ...pl.dir },
        radius: pl.radius,
        ballRadius: pl.ballRadius,
        velTan: { ...pl.velTan },
        collectedOrbs: pl.collectedOrbs,
      };
      for (let i = 0; i < room.aiAgents.length; i++) {
        const ai = room.aiAgents[i];
        if (!ai.alive) continue;
        const avgR = (pComp.radius + ai.radius) * 0.5;
        const sep = pComp.ballRadius + ai.ballRadius;
        const dot = dotVec3(pComp.dir, ai.dir);
        if ((2 - 2 * dot) * avgR * avgR >= sep * sep) continue;
        const res = resolveBallPairInteraction(pComp, ai);
        if (res.collided) {
          if (res.absorbed) {
            if (res.winnerIndex === 0) {
              pl.collectedOrbs = pComp.collectedOrbs;
              pl.ballRadius = pComp.ballRadius;
              pl.radius = terrainRadiusAt(pl.dir.x, pl.dir.y, pl.dir.z) + pl.ballRadius;
            } else if (res.winnerIndex === 1) {
              this.broadcastToRoom(room, {
                type: 'player:eaten',
                victimId: pl.id,
                killerId: `ai_${ai.id}`,
                killerCode: `AI-${ai.id}`,
                newEpoch: pl.epoch + 1,
                respawnDir: pl.dir,
                respawnForwardTan: pl.forwardTan,
              });
              this.resetRoomForRestart(
                room,
                `${pl.code} was eaten by AI-${ai.id}! Restarting match...`,
              );
              return;
            }
          } else {
            const chip = applyCollisionDiameterLoss(pComp, ai, room.elapsedTime, room.pairChipTimes);
            if (chip.triggered) {
              pl.collectedOrbs = pComp.collectedOrbs;
              pl.ballRadius = pComp.ballRadius;
              pl.radius = terrainRadiusAt(pl.dir.x, pl.dir.y, pl.dir.z) + pl.ballRadius;
              ai.radius = terrainRadiusAt(ai.dir.x, ai.dir.y, ai.dir.z) + ai.ballRadius;
            }
          }
        }
      }
    }

    // 4. Authoritative Player vs Player >= 2x predation & 0.5s collision chip-down
    for (let i = 0; i < playerArr.length; i++) {
      const a = playerArr[i];
      if (!a.alive) continue;
      for (let j = i + 1; j < playerArr.length; j++) {
        const b = playerArr[j];
        if (!b.alive) continue;
        const avgR = (a.radius + b.radius) * 0.5;
        const sep = a.ballRadius + b.ballRadius;
        const dot = dotVec3(a.dir, b.dir);
        if ((2 - 2 * dot) * avgR * avgR >= sep * sep) continue;

        const cA: CompetingBall = {
          id: 1000 + i,
          alive: true,
          dir: { ...a.dir },
          radius: a.radius,
          ballRadius: a.ballRadius,
          velTan: { ...a.velTan },
          collectedOrbs: a.collectedOrbs,
        };
        const cB: CompetingBall = {
          id: 1000 + j,
          alive: true,
          dir: { ...b.dir },
          radius: b.radius,
          ballRadius: b.ballRadius,
          velTan: { ...b.velTan },
          collectedOrbs: b.collectedOrbs,
        };
        const res = resolveBallPairInteraction(cA, cB);
        if (res.collided) {
          if (res.absorbed) {
            if (res.winnerIndex === 0) {
              this.broadcastToRoom(room, {
                type: 'player:eaten',
                victimId: b.id,
                killerId: a.id,
                killerCode: a.code,
                newEpoch: b.epoch + 1,
                respawnDir: b.dir,
                respawnForwardTan: b.forwardTan,
              });
              this.resetRoomForRestart(
                room,
                `${b.code} was eaten by ${a.code}! Restarting match...`,
              );
              return;
            } else if (res.winnerIndex === 1) {
              this.broadcastToRoom(room, {
                type: 'player:eaten',
                victimId: a.id,
                killerId: b.id,
                killerCode: b.code,
                newEpoch: a.epoch + 1,
                respawnDir: a.dir,
                respawnForwardTan: a.forwardTan,
              });
              this.resetRoomForRestart(
                room,
                `${a.code} was eaten by ${b.code}! Restarting match...`,
              );
              return;
            }
          } else {
            const chip = applyCollisionDiameterLoss(cA, cB, room.elapsedTime, room.pairChipTimes);
            if (chip.triggered) {
              a.collectedOrbs = cA.collectedOrbs;
              a.ballRadius = cA.ballRadius;
              a.radius = terrainRadiusAt(a.dir.x, a.dir.y, a.dir.z) + a.ballRadius;
              b.collectedOrbs = cB.collectedOrbs;
              b.ballRadius = cB.ballRadius;
              b.radius = terrainRadiusAt(b.dir.x, b.dir.y, b.dir.z) + b.ballRadius;
            }
          }
        }
      }
    }

    // 5. Sky Meteor Strikes every 5s after 5 minutes (300s)
    if (room.elapsedTime >= room.nextMeteorAt) {
      while (room.elapsedTime >= room.nextMeteorAt) {
        room.nextMeteorAt += METEOR_INTERVAL_SEC;
      }
      let maxBallRadius = BALL_RADIUS_UNITS;
      for (let i = 0; i < playerArr.length; i++) {
        if (playerArr[i].alive && playerArr[i].ballRadius > maxBallRadius) {
          maxBallRadius = playerArr[i].ballRadius;
        }
      }
      for (let i = 0; i < room.aiAgents.length; i++) {
        if (room.aiAgents[i].alive && room.aiAgents[i].ballRadius > maxBallRadius) {
          maxBallRadius = room.aiAgents[i].ballRadius;
        }
      }
      const alivePlayers = playerArr.filter((p) => p.alive);
      const targetDir = pickSafeMeteorTargetDir(alivePlayers, maxBallRadius);
      const startPos = computeMeteorSkyStartPos(targetDir, maxBallRadius);
      const meteorId = room.meteorSeq++;
      room.meteors.push({
        id: meteorId,
        targetDir,
        meteorRadius: maxBallRadius,
        age: 0,
        fallDuration: METEOR_FALL_DURATION_SEC,
      });
      this.broadcastToRoom(room, {
        type: 'meteor:spawn',
        id: meteorId,
        targetDir,
        startPos,
        meteorRadius: maxBallRadius,
        fallDuration: METEOR_FALL_DURATION_SEC,
      });
    }

    // Advance active meteors & resolve impact destruction + diameter halving
    for (let m = room.meteors.length - 1; m >= 0; m--) {
      const mt = room.meteors[m];
      mt.age += dt;
      if (mt.age < mt.fallDuration) continue;

      room.meteors.splice(m, 1);
      const destroyedIds: number[] = [];
      const obsRing = Math.min(4, Math.max(1, Math.ceil((mt.meteorRadius * 1.2 + 24) / 56)));
      room.colliderGrid.queryNearby(mt.targetDir, nearby, obsRing);
      for (let k = 0; k < nearby.length; k++) {
        const obs = nearby[k];
        if (obs.destroyed) continue;
        const obsBlast = mt.meteorRadius * 1.15 + obs.radius * 0.5;
        const d = dotVec3(mt.targetDir, obs.dir);
        const chordSq = Math.max(0, 2 - 2 * d) * PLANET_BASE_RADIUS * PLANET_BASE_RADIUS;
        if (chordSq <= obsBlast * obsBlast) {
          obs.destroyed = true;
          if (!room.destroyedObstacleIds.has(obs.id)) {
            room.destroyedObstacleIds.add(obs.id);
            destroyedIds.push(obs.id);
          }
        }
      }

      for (let i = 0; i < room.aiAgents.length; i++) {
        const ai = room.aiAgents[i];
        if (!ai.alive) continue;
        const ballBlast = mt.meteorRadius + ai.ballRadius * 0.85;
        const d = dotVec3(mt.targetDir, ai.dir);
        const chordSq = Math.max(0, 2 - 2 * d) * PLANET_BASE_RADIUS * PLANET_BASE_RADIUS;
        if (chordSq <= ballBlast * ballBlast) {
          if (halveBallDiameter(ai)) {
            ai.radius = terrainRadiusAt(ai.dir.x, ai.dir.y, ai.dir.z) + ai.ballRadius;
          }
        }
      }

      for (let i = 0; i < playerArr.length; i++) {
        const pl = playerArr[i];
        if (!pl.alive) continue;
        const ballBlast = mt.meteorRadius + pl.ballRadius * 0.85;
        const d = dotVec3(mt.targetDir, pl.dir);
        const chordSq = Math.max(0, 2 - 2 * d) * PLANET_BASE_RADIUS * PLANET_BASE_RADIUS;
        if (chordSq <= ballBlast * ballBlast) {
          const pComp: CompetingBall = {
            id: 1000 + i,
            alive: true,
            dir: { ...pl.dir },
            radius: pl.radius,
            ballRadius: pl.ballRadius,
            velTan: { ...pl.velTan },
            collectedOrbs: pl.collectedOrbs,
          };
          if (halveBallDiameter(pComp)) {
            pl.ballRadius = pComp.ballRadius;
            pl.collectedOrbs = pComp.collectedOrbs;
            pl.radius = terrainRadiusAt(pl.dir.x, pl.dir.y, pl.dir.z) + pl.ballRadius;
          }
        }
      }

      this.broadcastToRoom(room, {
        type: 'meteor:impact',
        id: mt.id,
        targetDir: mt.targetDir,
        meteorRadius: mt.meteorRadius,
        destroyedObstacleIds: destroyedIds,
      });
    }
  }

  private buildCompactAI(room: RoomSession): CompactAISnapshot[] {
    return room.aiAgents.map((ai) => ({
      id: ai.id,
      a: ai.alive ? 1 : 0,
      dx: Math.round(ai.dir.x * 1e5) / 1e5,
      dy: Math.round(ai.dir.y * 1e5) / 1e5,
      dz: Math.round(ai.dir.z * 1e5) / 1e5,
      br: Math.round(ai.ballRadius * 1e3) / 1e3,
      o: Math.round(ai.collectedOrbs * 10) / 10,
    }));
  }

  private sendToClient(client: ConnectedClient, msg: ServerToClientMessage): void {
    if (client.ws.readyState === 1) {
      client.ws.send(JSON.stringify(msg));
    }
  }

  private broadcastToRoom(
    room: RoomSession,
    msg: ServerToClientMessage,
    excludeClientId?: string,
  ): void {
    const payload = JSON.stringify(msg);
    for (const pid of room.players.keys()) {
      if (pid === excludeClientId) continue;
      const c = this.clientsById.get(pid);
      if (c && c.ws.readyState === 1) {
        c.ws.send(payload);
      }
    }
  }
}
