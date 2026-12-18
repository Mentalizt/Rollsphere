import test from 'node:test';
import assert from 'node:assert/strict';
import type { WebSocket } from 'ws';
import {
  AI_BALL_COUNT,
  ENERGY_ORB_COUNT,
  METEOR_FALL_DURATION_SEC,
  METEOR_PLAYER_SAFE_MARGIN,
  ORB_BEAM_HEIGHT,
  PLANET_BASE_RADIUS,
} from '../world/constants.ts';
import type { ServerToClientMessage } from '../world/multiplayerTypes.ts';
import { dotVec3, terrainRadiusAt } from '../world/terrainMath.ts';
import { generateWorldCollidersOnly } from '../world/worldColliders.ts';
import { generatePlayerCode, MultiplayerCoordinator } from './multiplayerRoom.ts';

function createMockSocket() {
  const sent: ServerToClientMessage[] = [];
  const ws = {
    readyState: 1,
    OPEN: 1,
    send(payload: string) {
      sent.push(JSON.parse(payload) as ServerToClientMessage);
    },
  } as unknown as WebSocket;
  return { ws, sent };
}

test('pure-Node world collider generation runs cleanly and produces valid obstacles', () => {
  const colliders = generateWorldCollidersOnly();
  assert.ok(colliders.length >= 2500, `Expected full collider set, got ${colliders.length}`);
  assert.ok(colliders.some((c) => c.kind === 'rock' && c.rockTransform !== undefined));
  assert.ok(colliders.some((c) => c.kind === 'tree'));
  assert.ok(colliders.some((c) => c.kind === 'plant' && c.alwaysSmashable === true));
});

test('multiplayer player-code matching resets world, spawns players randomly apart, and syncs orb collection', () => {
  const existing = new Set<string>(['ABCDE']);
  const gen = generatePlayerCode(existing);
  assert.equal(gen.length, 5);
  assert.ok(!existing.has(gen));

  const coordinator = new MultiplayerCoordinator(false);
  try {
    const sock1 = createMockSocket();
    const sock2 = createMockSocket();
    const c1 = coordinator.registerClient(sock1.ws);
    const c2 = coordinator.registerClient(sock2.ws);

    assert.equal(sock1.sent[0].type, 'welcome');
    assert.equal(sock2.sent[0].type, 'welcome');
    assert.notEqual(c1.code, c2.code);

    // Self-code and unknown-code fail cleanly
    const selfRes = coordinator.matchPlayersByCode(c1, c1.code);
    assert.equal(selfRes.ok, false);
    const missingRes = coordinator.matchPlayersByCode(c1, 'ZZZZZ');
    assert.equal(missingRes.ok, false);

    // Matching valid player code creates reset room & spawns players cleanly apart
    const matchRes = coordinator.matchPlayersByCode(c1, c2.code);
    assert.equal(matchRes.ok, true);
    assert.ok(matchRes.roomId);

    const start1 = sock1.sent.find((m) => m.type === 'match:start');
    const start2 = sock2.sent.find((m) => m.type === 'match:start');
    assert.ok(start1 && start1.type === 'match:start');
    assert.ok(start2 && start2.type === 'match:start');
    assert.equal(start1.elapsedTime, 0);
    assert.equal(start1.matchSeq, 1);
    assert.equal(start1.orbs.length, ENERGY_ORB_COUNT);
    assert.equal(start1.ai.length, AI_BALL_COUNT);
    assert.deepEqual(start1.destroyedObstacleIds, []);
    assert.equal(start1.players.length, 2);

    const p1 = start1.players.find((p) => p.id === c1.id)!;
    const p2 = start1.players.find((p) => p.id === c2.id)!;
    const r = terrainRadiusAt(p1.dir.x, p1.dir.y, p1.dir.z);
    const spawnDist = Math.hypot(p1.dir.x - p2.dir.x, p1.dir.y - p2.dir.y, p1.dir.z - p2.dir.z) * r;
    assert.ok(spawnDist >= 60, `Expected distinct spawns >= 60u apart, got ${spawnDist.toFixed(1)}`);

    // Room stays paused while waiting for all players to report match:ready
    coordinator.tickRooms(0.1);
    const roomBeforeReady = coordinator.getRoom(matchRes.roomId!)!;
    assert.equal(roomBeforeReady.phase, 'loading');
    assert.equal(roomBeforeReady.elapsedTime, 0);

    coordinator.handleMessage(
      c1.id,
      JSON.stringify({ type: 'match:ready', roomId: start1.roomId, matchSeq: start1.matchSeq }),
    );
    assert.equal(roomBeforeReady.phase, 'loading');
    assert.equal(sock1.sent.some((m) => m.type === 'match:begin'), false);

    coordinator.handleMessage(
      c2.id,
      JSON.stringify({ type: 'match:ready', roomId: start2.roomId, matchSeq: start2.matchSeq }),
    );
    assert.equal(roomBeforeReady.phase, 'playing');
    assert.ok(sock1.sent.some((m) => m.type === 'match:begin' && m.matchSeq === 1));
    assert.ok(sock2.sent.some((m) => m.type === 'match:begin' && m.matchSeq === 1));

    // Move player 1 onto orb[0] and collect authoritatively
    const orb0Dir = start1.orbs[0];
    const orb0GroundR = terrainRadiusAt(orb0Dir.x, orb0Dir.y, orb0Dir.z);
    coordinator.handleMessage(
      c1.id,
      JSON.stringify({
        type: 'player:state',
        dir: orb0Dir,
        radius: orb0GroundR + 1.0,
        velTan: { x: 0, y: 0, z: 0 },
        forwardTan: p1.forwardTan,
      }),
    );
    coordinator.handleMessage(
      c1.id,
      JSON.stringify({
        type: 'orb:collect',
        indices: [0],
      }),
    );

    const collectedBroadcast1 = sock1.sent.find((m) => m.type === 'orb:collected');
    const collectedBroadcast2 = sock2.sent.find((m) => m.type === 'orb:collected');
    assert.ok(collectedBroadcast1 && collectedBroadcast1.type === 'orb:collected');
    assert.ok(collectedBroadcast2 && collectedBroadcast2.type === 'orb:collected');
    assert.equal(collectedBroadcast1.collectorPlayerId, c1.id);
    assert.equal(collectedBroadcast1.collectorOrbs, 1);
    assert.ok(ORB_BEAM_HEIGHT > 100);
  } finally {
    coordinator.dispose();
  }
});

test('multiplayer epoch protects respawned victim from stale packets and tickRooms advances AI + lag-safe orb collect', () => {
  const coordinator = new MultiplayerCoordinator(false);
  try {
    const sock1 = createMockSocket();
    const sock2 = createMockSocket();
    const c1 = coordinator.registerClient(sock1.ws);
    const c2 = coordinator.registerClient(sock2.ws);
    const matchRes = coordinator.matchPlayersByCode(c1, c2.code);
    assert.equal(matchRes.ok, true);

    const start1 = sock1.sent.find((m) => m.type === 'match:start')!;
    assert.equal(start1.type, 'match:start');
    const p1 = start1.players.find((p) => p.id === c1.id)!;
    const p2 = start1.players.find((p) => p.id === c2.id)!;
    assert.equal(p1.epoch, 0);
    assert.equal(p2.epoch, 0);

    coordinator.handleMessage(
      c1.id,
      JSON.stringify({ type: 'match:ready', roomId: start1.roomId, matchSeq: start1.matchSeq }),
    );
    coordinator.handleMessage(
      c2.id,
      JSON.stringify({ type: 'match:ready', roomId: start1.roomId, matchSeq: start1.matchSeq }),
    );

    // Room stays stationary until a player presses a movement input
    const room = coordinator.getRoom(matchRes.roomId!)!;
    const ai0Before = { ...room.aiAgents[0].dir };
    coordinator.tickRooms(0.05);
    assert.equal(room.elapsedTime, 0);
    assert.deepEqual(room.aiAgents[0].dir, ai0Before);

    // Once a player sends movement input, simulation & AI advance cleanly
    coordinator.handleMessage(
      c1.id,
      JSON.stringify({
        type: 'player:state',
        epoch: 0,
        dir: p1.dir,
        radius: p1.radius,
        velTan: { x: 4, y: 0, z: 0 },
        forwardTan: p1.forwardTan,
      }),
    );
    coordinator.tickRooms(0.05);
    const ai0Moved = Math.hypot(
      room.aiAgents[0].dir.x - ai0Before.x,
      room.aiAgents[0].dir.y - ai0Before.y,
      room.aiAgents[0].dir.z - ai0Before.z,
    );
    assert.ok(ai0Moved > 1e-5, `Expected tickRooms to move AI ball, delta=${ai0Moved}`);

    // Lag-tolerant orb:collect carrying collector's exact dir even before player:state caught up
    const orb1Dir = room.orbs[1].dir;
    const orb1GroundR = terrainRadiusAt(orb1Dir.x, orb1Dir.y, orb1Dir.z);
    // Position c1 ~12 units away from orb1 (within 28u tolerance window)
    const offsetDir = {
      x: orb1Dir.x,
      y: orb1Dir.y + 0.01,
      z: orb1Dir.z,
    };
    const lenOff = Math.hypot(offsetDir.x, offsetDir.y, offsetDir.z);
    offsetDir.x /= lenOff;
    offsetDir.y /= lenOff;
    offsetDir.z /= lenOff;
    coordinator.handleMessage(
      c1.id,
      JSON.stringify({
        type: 'player:state',
        epoch: 0,
        dir: offsetDir,
        radius: orb1GroundR + 1,
        velTan: { x: 0, y: 0, z: 0 },
        forwardTan: p1.forwardTan,
      }),
    );
    coordinator.handleMessage(
      c1.id,
      JSON.stringify({
        type: 'orb:collect',
        indices: [1],
        dir: orb1Dir,
        radius: orb1GroundR + 1,
      }),
    );
    const collected1 = sock1.sent.find((m) => m.type === 'orb:collected' && m.index === 1);
    assert.ok(collected1, 'Expected lag-tolerant orb:collect with collection dir to succeed');

    // Simulate c1 growing to 3x c2 and eating c2 -> resets entire match into loading phase (matchSeq: 2, epoch: 1)
    const roomP1 = room.players.get(c1.id)!;
    const roomP2 = room.players.get(c2.id)!;
    const gR = terrainRadiusAt(roomP1.dir.x, roomP1.dir.y, roomP1.dir.z);
    roomP1.ballRadius = 3.2;
    roomP1.radius = gR + 3.2;
    roomP1.collectedOrbs = 12;
    roomP2.dir = { ...roomP1.dir };
    roomP2.radius = gR + 1.0;

    coordinator.tickRooms(0.05);

    const eatenMsg = sock2.sent.find((m) => m.type === 'player:eaten' && m.victimId === c2.id);
    assert.ok(eatenMsg && eatenMsg.type === 'player:eaten', 'Expected authoritative PvP player:eaten broadcast');
    assert.equal(eatenMsg.newEpoch, 1);

    const restart1 = sock1.sent.find((m) => m.type === 'match:start' && m.matchSeq === 2);
    const restart2 = sock2.sent.find((m) => m.type === 'match:start' && m.matchSeq === 2);
    assert.ok(restart1 && restart1.type === 'match:start', 'Expected full match restart broadcast on player death');
    assert.ok(restart2 && restart2.type === 'match:start');
    assert.equal(restart1.elapsedTime, 0);
    assert.equal(room.phase, 'loading');
    assert.equal(room.elapsedTime, 0);
    assert.equal(roomP1.ballRadius, 1.0);
    assert.equal(roomP2.ballRadius, 1.0);
    assert.equal(roomP1.collectedOrbs, 0);
    assert.equal(roomP2.collectedOrbs, 0);
    assert.equal(roomP1.epoch, 1);
    assert.equal(roomP2.epoch, 1);

    // Simulation remains paused until BOTH players send match:ready for matchSeq 2
    coordinator.tickRooms(0.1);
    assert.equal(room.elapsedTime, 0);
    coordinator.handleMessage(
      c1.id,
      JSON.stringify({ type: 'match:ready', roomId: restart1.roomId, matchSeq: 2 }),
    );
    coordinator.tickRooms(0.1);
    assert.equal(room.elapsedTime, 0);
    coordinator.handleMessage(
      c2.id,
      JSON.stringify({ type: 'match:ready', roomId: restart2.roomId, matchSeq: 2 }),
    );
    assert.equal(room.phase, 'playing');
    assert.ok(sock1.sent.some((m) => m.type === 'match:begin' && m.matchSeq === 2));

    const respawnDirBeforeStale = { ...roomP2.dir };
    // Stale player:state with epoch: 0 near killer MUST be rejected
    coordinator.handleMessage(
      c2.id,
      JSON.stringify({
        type: 'player:state',
        epoch: 0,
        dir: roomP1.dir,
        radius: gR + 1.0,
        velTan: { x: 0, y: 0, z: 0 },
        forwardTan: p2.forwardTan,
      }),
    );
    assert.deepEqual(roomP2.dir, respawnDirBeforeStale);

    // Fresh player:state with new epoch: 1 updates victim cleanly
    const freshDir = { ...respawnDirBeforeStale };
    freshDir.y += 0.002;
    const fl = Math.hypot(freshDir.x, freshDir.y, freshDir.z);
    freshDir.x /= fl;
    freshDir.y /= fl;
    freshDir.z /= fl;
    coordinator.handleMessage(
      c2.id,
      JSON.stringify({
        type: 'player:state',
        epoch: 1,
        dir: freshDir,
        radius: terrainRadiusAt(freshDir.x, freshDir.y, freshDir.z) + 1,
        velTan: { x: 0, y: 0, z: 0 },
        forwardTan: p2.forwardTan,
      }),
    );
    assert.ok(Math.hypot(roomP2.dir.x - freshDir.x, roomP2.dir.y - freshDir.y, roomP2.dir.z - freshDir.z) < 1e-6);
  } finally {
    coordinator.dispose();
  }
});

test('multiplayer triggers 0.5s collision diameter loss and 5-minute sky meteors that avoid players, smash props, and halve balls', () => {
  const coordinator = new MultiplayerCoordinator(false);
  try {
    const sock1 = createMockSocket();
    const sock2 = createMockSocket();
    const c1 = coordinator.registerClient(sock1.ws);
    const c2 = coordinator.registerClient(sock2.ws);
    const matchRes = coordinator.matchPlayersByCode(c1, c2.code);
    assert.equal(matchRes.ok, true);
    const start1 = sock1.sent.find((m) => m.type === 'match:start')!;
    assert.equal(start1.type, 'match:start');
    coordinator.handleMessage(
      c1.id,
      JSON.stringify({ type: 'match:ready', roomId: start1.roomId, matchSeq: start1.matchSeq }),
    );
    coordinator.handleMessage(
      c2.id,
      JSON.stringify({ type: 'match:ready', roomId: start1.roomId, matchSeq: start1.matchSeq }),
    );
    const p1Init = start1.players.find((p) => p.id === c1.id)!;
    coordinator.handleMessage(
      c1.id,
      JSON.stringify({
        type: 'player:state',
        epoch: 0,
        dir: p1Init.dir,
        radius: p1Init.radius,
        velTan: { x: 5, y: 0, z: 0 },
        forwardTan: p1Init.forwardTan,
      }),
    );

    interface TestRoomShape {
      elapsedTime: number;
      nextMeteorAt: number;
      players: Map<
        string,
        { dir: { x: number; y: number; z: number }; radius: number; ballRadius: number; collectedOrbs: number }
      >;
      aiAgents: Array<{
        id: number;
        alive: boolean;
        dir: { x: number; y: number; z: number };
        radius: number;
        ballRadius: number;
        collectedOrbs: number;
      }>;
      colliders: Array<{
        id: number;
        height: number;
        destroyed?: boolean;
        dir: { x: number; y: number; z: number };
      }>;
      orbs: Array<{
        active: boolean;
        dir: { x: number; y: number; z: number };
      }>;
    }

    const room = (coordinator as unknown as { rooms: Map<string, TestRoomShape> }).rooms.get(
      matchRes.roomId!,
    )!;

    // 1. Comparable PvP collision -> larger loses 0.5 diam (0.25 radius), smaller loses 2.0 diam (1.0 radius) every 0.5s
    const p1 = room.players.get(c1.id)!;
    const p2 = room.players.get(c2.id)!;
    const colGround = terrainRadiusAt(p1.dir.x, p1.dir.y, p1.dir.z);
    p1.ballRadius = 6.0; // diam 12
    p1.radius = colGround + 6.0;
    p2.dir = { ...p1.dir };
    p2.ballRadius = 4.0; // diam 8 (< 2x ratio)
    p2.radius = colGround + 4.0;

    coordinator.tickRooms(0.05);
    assert.ok(Math.abs(p1.ballRadius - 5.75) < 1e-5, `Expected larger ball 6 -> 5.75, got ${p1.ballRadius}`);
    assert.ok(Math.abs(p2.ballRadius - 3.0) < 1e-5, `Expected smaller ball 4 -> 3.0, got ${p2.ballRadius}`);

    // Within 0.5s cooldown -> no additional loss
    p2.dir = { ...p1.dir };
    coordinator.tickRooms(0.2);
    assert.ok(Math.abs(p1.ballRadius - 5.75) < 1e-5);
    assert.ok(Math.abs(p2.ballRadius - 3.0) < 1e-5);

    // 2. Advance room to 5 minutes -> spawns meteor with largest ball radius safely away from players
    p2.dir = { x: -p1.dir.x, y: -p1.dir.y, z: -p1.dir.z };
    p2.radius = terrainRadiusAt(p2.dir.x, p2.dir.y, p2.dir.z) + p2.ballRadius;
    p1.ballRadius = 14.0; // diameter 28 = largest on map
    p1.radius = terrainRadiusAt(p1.dir.x, p1.dir.y, p1.dir.z) + 14.0;
    room.elapsedTime = 299.98;
    room.nextMeteorAt = 300;
    coordinator.tickRooms(0.05);

    const spawnMsg = sock1.sent.find((m) => m.type === 'meteor:spawn');
    assert.ok(spawnMsg && spawnMsg.type === 'meteor:spawn', 'Expected meteor:spawn broadcast at >= 300s');
    assert.equal(spawnMsg.meteorRadius, 14.0);

    // Must be >= meteorRadius + playerRadius + 75 away from both players
    for (const pl of [p1, p2]) {
      const chord = Math.sqrt(Math.max(0, 2 - 2 * dotVec3(spawnMsg.targetDir, pl.dir))) * PLANET_BASE_RADIUS;
      assert.ok(
        chord >= spawnMsg.meteorRadius + pl.ballRadius + METEOR_PLAYER_SAFE_MARGIN - 1e-2,
        `Meteor too close to MP player: chord=${chord.toFixed(1)}`,
      );
    }

    // Place an AI ball inside targetDir: during descent AI actively flees away from the incoming warning zone
    const aiDodger = room.aiAgents[0];
    aiDodger.alive = true;
    aiDodger.dir = { ...spawnMsg.targetDir };
    aiDodger.ballRadius = 10.0;
    aiDodger.radius = terrainRadiusAt(aiDodger.dir.x, aiDodger.dir.y, aiDodger.dir.z) + 10.0;

    const nearbyObs = room.colliders.find((c) => {
      const chord = Math.sqrt(Math.max(0, 2 - 2 * dotVec3(c.dir, spawnMsg.targetDir))) * PLANET_BASE_RADIUS;
      return !c.destroyed && c.height > 18 && chord <= spawnMsg.meteorRadius;
    });

    // Step almost to impact so aiDodger runs clear, then place aiCaught inside blast zone on impact tick
    const preImpactSlices = Math.floor((METEOR_FALL_DURATION_SEC - 0.1) / 0.05);
    for (let s = 0; s < preImpactSlices; s++) {
      coordinator.tickRooms(0.05);
    }
    const dodgedDist =
      Math.sqrt(Math.max(0, 2 - 2 * dotVec3(aiDodger.dir, spawnMsg.targetDir))) * PLANET_BASE_RADIUS;
    assert.ok(dodgedDist > 12, `Expected AI to flee incoming meteor ring, moved ${dodgedDist.toFixed(1)}u`);

    for (const orb of room.orbs) {
      if (!orb.active) continue;
      const chord = Math.sqrt(Math.max(0, 2 - 2 * dotVec3(orb.dir, spawnMsg.targetDir))) * PLANET_BASE_RADIUS;
      if (chord < 40) orb.active = false;
    }
    for (const otherAi of room.aiAgents) {
      if (otherAi.id === room.aiAgents[1].id || !otherAi.alive) continue;
      const chord = Math.sqrt(Math.max(0, 2 - 2 * dotVec3(otherAi.dir, spawnMsg.targetDir))) * PLANET_BASE_RADIUS;
      if (chord < 40) {
        otherAi.dir = { x: -spawnMsg.targetDir.x, y: -spawnMsg.targetDir.y, z: -spawnMsg.targetDir.z };
        otherAi.radius = terrainRadiusAt(otherAi.dir.x, otherAi.dir.y, otherAi.dir.z) + otherAi.ballRadius;
      }
    }

    const aiCaught = room.aiAgents[1];
    aiCaught.alive = true;
    aiCaught.dir = { ...spawnMsg.targetDir };
    aiCaught.ballRadius = 10.0; // diameter 20 -> must halve to radius 5.0 (diameter 10)
    aiCaught.radius = terrainRadiusAt(aiCaught.dir.x, aiCaught.dir.y, aiCaught.dir.z) + 10.0;

    for (let s = 0; s < 8; s++) {
      coordinator.tickRooms(0.05);
    }

    const impactMsg = sock1.sent.find((m) => m.type === 'meteor:impact' && m.id === spawnMsg.id);
    assert.ok(impactMsg && impactMsg.type === 'meteor:impact', 'Expected meteor:impact broadcast');
    assert.ok(
      aiCaught.ballRadius <= 5.01,
      `Expected AI caught in meteor blast to halve from 10.0 -> 5.0, got ${aiCaught.ballRadius}`,
    );
    if (nearbyObs) {
      assert.equal(nearbyObs.destroyed, true);
      assert.ok(impactMsg.destroyedObstacleIds.includes(nearbyObs.id));
    }
  } finally {
    coordinator.dispose();
  }
});



