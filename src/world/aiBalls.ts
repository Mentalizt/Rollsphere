import * as THREE from 'three';
import {
  AI_BALL_COUNT,
  BALL_RADIUS_UNITS,
  ENERGY_ORB_COUNT,
  PLANET_BASE_RADIUS,
} from './constants';
import { EnergyOrbManager } from './proceduralAssets';
import {
  createContactShadowTexture,
  createEarthBallBumpTexture,
  createEarthBallTexture,
} from './proceduralTextures';
import {
  applyCollisionDiameterLoss,
  applyOrbGrowth,
  canAbsorbBall,
  CompetingBall,
  computeAIFleeRadius,
  computeAIHuntRadius,
  computeAISmartSteer,
  computeBallAccelMultiplier,
  computeBallMaxSpeed,
  crossVec3,
  dotVec3,
  evaluateComparableRivalIntent,
  halveBallDiameter,
  normalizeVec3,
  ObstacleCollider,
  parallelTransport,
  resolveBallPairInteraction,
  resolveObstacleCollisions,
  SpatialColliderGrid,
  terrainNormalAt,
  terrainRadiusAt,
  Vec3,
} from './terrainMath';
import type { MeteorThreatZone } from './meteorSystem';

function seededRandom(seed: number): () => number {
  let s = seed % 2147483647;
  if (s <= 0) s += 2147483646;
  return () => {
    s = (s * 16807) % 2147483647;
    return (s - 1) / 2147483646;
  };
}

interface AIBallAgent extends CompetingBall {
  baseSpeed: number;
  fwdTan: Vec3;
  rotQuat: THREE.Quaternion;
  targetOrbIdx: number;
  blacklistOrbIdx: number;
  blacklistTimer: number;
  avoidBias: 1 | -1;
  escapeTimer: number;
  progressTimer: number;
  checkDir: Vec3;
  targetDir?: Vec3;
  targetBallRadius?: number;
}

export interface AIStepOutput {
  playerAbsorbedCount: number;
  playerOrbGainedFromEat: number;
  playerWasEaten: boolean;
  playerCollidedWithAI: boolean;
  playerChipped: boolean;
  smashedTreeIds: number[];
}

export class AIBallManager {
  public readonly group = new THREE.Group();

  private readonly sphereGeo: THREE.SphereGeometry;
  private readonly sphereMat: THREE.MeshStandardMaterial;
  private readonly sphereMesh: THREE.InstancedMesh;

  private readonly shadowTex: THREE.CanvasTexture;
  private readonly shadowGeo: THREE.CircleGeometry;
  private readonly shadowMat: THREE.MeshBasicMaterial;
  private readonly shadowMesh: THREE.InstancedMesh;

  private readonly soilTex: THREE.CanvasTexture;
  private readonly soilBump: THREE.CanvasTexture;

  private readonly baseColors = new Float32Array(AI_BALL_COUNT * 3);
  private readonly agents: AIBallAgent[] = [];
  private readonly nearbyScratch: ObstacleCollider[] = [];
  private readonly claimedOrbCounts = new Int16Array(ENERGY_ORB_COUNT);
  private readonly pairChipTimes = new Map<number, number>();
  private rng = seededRandom(424242);
  private shadowsEnabled = true;
  private contactShadowsEnabled = true;
  private stepCounter = 0;
  private readonly lastVisibleAgentIdx = new Int16Array(AI_BALL_COUNT);
  private lastVisCount = -1;

  private readonly _pos = new THREE.Vector3();
  private readonly _scale = new THREE.Vector3();
  private readonly _mat4 = new THREE.Matrix4();
  private readonly _quat = new THREE.Quaternion();
  private readonly _deltaQ = new THREE.Quaternion();
  private readonly _axis = new THREE.Vector3();
  private readonly _up = new THREE.Vector3();
  private readonly _zAxis = new THREE.Vector3(0, 0, 1);

  constructor(
    maxAnisotropy: number,
    enableShadows: boolean,
    colliderGrid: SpatialColliderGrid,
  ) {
    this.shadowsEnabled = enableShadows;
    this.contactShadowsEnabled = enableShadows;
    const aniso = Math.max(1, Math.min(1, maxAnisotropy));
    // 100% smooth sphere (zero protrusions), 64x64 earth/soil skin (Variant #1)
    this.soilTex = createEarthBallTexture(aniso);
    this.soilBump = createEarthBallBumpTexture(aniso);
    this.sphereGeo = new THREE.SphereGeometry(1.0, 22, 16);
    this.sphereMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: this.soilTex,
      bumpMap: this.soilBump,
      bumpScale: 0.05,
      roughness: 0.9,
      metalness: 0.02,
      envMapIntensity: 0.08,
    });
    this.sphereMesh = new THREE.InstancedMesh(this.sphereGeo, this.sphereMat, AI_BALL_COUNT);
    this.sphereMesh.castShadow = enableShadows;
    this.sphereMesh.receiveShadow = enableShadows;
    this.sphereMesh.frustumCulled = false;

    this.shadowTex = createContactShadowTexture();
    this.shadowGeo = new THREE.CircleGeometry(1.15, 16);
    this.shadowMat = new THREE.MeshBasicMaterial({
      map: this.shadowTex,
      transparent: true,
      depthWrite: false,
      opacity: 0.48,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    });
    this.shadowMesh = new THREE.InstancedMesh(this.shadowGeo, this.shadowMat, AI_BALL_COUNT);
    this.shadowMesh.visible = enableShadows;
    this.shadowMesh.renderOrder = 1;
    this.shadowMesh.frustumCulled = false;

    this.group.add(this.sphereMesh);
    this.group.add(this.shadowMesh);

    this.spawnAll(colliderGrid);
  }

  public spawnAll(
    colliderGrid: SpatialColliderGrid,
    playerDir: Vec3 = { x: 0, y: 0, z: 1 },
  ): void {
    this.agents.length = 0;
    this.pairChipTimes.clear();
    this.lastVisibleAgentIdx.fill(-1);
    this.lastVisCount = -1;
    this.rng = seededRandom(424242);
    const tint = new THREE.Color();

    for (let i = 0; i < AI_BALL_COUNT; i++) {
      const dir =
        i < 6
          ? this.findNearSpawnDir(i, colliderGrid, playerDir)
          : this.findGlobalClearDir(colliderGrid, playerDir);
      const groundR = terrainRadiusAt(dir.x, dir.y, dir.z);
      const ref: Vec3 = Math.abs(dir.y) < 0.9 ? { x: 0, y: 1, z: 0 } : { x: 1, y: 0, z: 0 };
      const fwd = normalizeVec3(crossVec3(ref, dir));

      // Individual AI base speed (16.0..22.5): competitive among AI while letting faster grown players catch fleeing prey
      const individualSpeed = 16.0 + this.rng() * 6.5;

      this.agents.push({
        id: i + 1,
        alive: true,
        dir,
        radius: groundR + BALL_RADIUS_UNITS,
        ballRadius: BALL_RADIUS_UNITS,
        velTan: { x: 0, y: 0, z: 0 },
        collectedOrbs: 0,
        baseSpeed: individualSpeed,
        fwdTan: fwd,
        rotQuat: new THREE.Quaternion(),
        targetOrbIdx: i % 500,
        blacklistOrbIdx: -1,
        blacklistTimer: 0,
        avoidBias: i % 2 === 0 ? 1 : -1,
        escapeTimer: 0,
        progressTimer: 0,
        checkDir: { ...dir },
      });

      // Subtle natural soil/clay/peat earth tone variations per AI ball
      tint.setHSL(0.065 + (this.rng() - 0.5) * 0.04, 0.22 + this.rng() * 0.14, 0.56 + this.rng() * 0.22);
      this.baseColors[i * 3 + 0] = tint.r;
      this.baseColors[i * 3 + 1] = tint.g;
      this.baseColors[i * 3 + 2] = tint.b;
      this.sphereMesh.setColorAt(i, tint);
    }

    if (this.sphereMesh.instanceColor) {
      this.sphereMesh.instanceColor.needsUpdate = true;
    }
    this.syncMeshes();
  }

  private isClearOfObstacles(dir: Vec3, groundR: number, grid: SpatialColliderGrid): boolean {
    grid.queryNearby(dir, this.nearbyScratch);
    for (let i = 0; i < this.nearbyScratch.length; i++) {
      const obs = this.nearbyScratch[i];
      const d = Math.hypot(
        dir.x * groundR - obs.dir.x * groundR,
        dir.y * groundR - obs.dir.y * groundR,
        dir.z * groundR - obs.dir.z * groundR,
      );
      if (d < obs.radius + BALL_RADIUS_UNITS + 2.5) return false;
    }
    return true;
  }

  private findNearSpawnDir(idx: number, grid: SpatialColliderGrid, playerDir: Vec3): Vec3 {
    const ref: Vec3 =
      Math.abs(playerDir.y) < 0.9 ? { x: 0, y: 1, z: 0 } : { x: 1, y: 0, z: 0 };
    const tanU = normalizeVec3(crossVec3(ref, playerDir));
    const tanV = normalizeVec3(crossVec3(playerDir, tanU));
    const baseAngle = Math.atan2(0.34, 0.24) + (idx - 2.5) * 0.52;
    for (let t = 0; t < 24; t++) {
      const ang = baseAngle + (this.rng() - 0.5) * 0.25;
      const distAng = 0.068 + idx * 0.015 + this.rng() * 0.018; // ~38..105 units from spawn
      const s = Math.sin(distAng);
      const c = Math.cos(distAng);
      const ca = Math.cos(ang);
      const sa = Math.sin(ang);
      const dir = normalizeVec3({
        x: playerDir.x * c + (tanU.x * ca + tanV.x * sa) * s,
        y: playerDir.y * c + (tanU.y * ca + tanV.y * sa) * s,
        z: playerDir.z * c + (tanU.z * ca + tanV.z * sa) * s,
      });
      const groundR = terrainRadiusAt(dir.x, dir.y, dir.z);
      if (this.isClearOfObstacles(dir, groundR, grid)) return dir;
    }
    return this.findGlobalClearDir(grid, playerDir);
  }

  private findGlobalClearDir(grid: SpatialColliderGrid, playerDir: Vec3): Vec3 {
    for (let t = 0; t < 32; t++) {
      const u = this.rng() * 2 - 1;
      const theta = this.rng() * Math.PI * 2;
      const s = Math.sqrt(1 - u * u);
      const dir = { x: Math.cos(theta) * s, y: u, z: Math.sin(theta) * s };
      if (dotVec3(dir, playerDir) > 0.996) continue; // keep spawn pad clear
      const groundR = terrainRadiusAt(dir.x, dir.y, dir.z);
      if (this.isClearOfObstacles(dir, groundR, grid)) return dir;
    }
    const u = this.rng() * 2 - 1;
    const theta = this.rng() * Math.PI * 2;
    const s = Math.sqrt(1 - u * u);
    return { x: Math.cos(theta) * s, y: u, z: Math.sin(theta) * s };
  }

  private tangentToTarget(fromDir: Vec3, toDir: Vec3): Vec3 {
    const d = dotVec3(toDir, fromDir);
    return normalizeVec3({
      x: toDir.x - d * fromDir.x,
      y: toDir.y - d * fromDir.y,
      z: toDir.z - d * fromDir.z,
    });
  }

  public getAliveCount(): number {
    let n = 0;
    for (let i = 0; i < this.agents.length; i++) {
      if (this.agents[i].alive) n++;
    }
    return n;
  }

  public getRenderedCount(): number {
    return this.sphereMesh.count;
  }

  public getMaxRadius(): number {
    let m = 0;
    for (let i = 0; i < this.agents.length; i++) {
      if (this.agents[i].alive && this.agents[i].ballRadius > m) {
        m = this.agents[i].ballRadius;
      }
    }
    return m;
  }

  public setShadowsEnabled(enabled: boolean): void {
    this.setShadowOptions({
      castReceive: enabled,
      contactEnabled: enabled,
      contactOpacity: this.shadowMat.opacity,
    });
  }

  public setShadowOptions(opts: {
    castReceive: boolean;
    contactEnabled: boolean;
    contactOpacity: number;
  }): void {
    const contactChanged =
      this.contactShadowsEnabled !== opts.contactEnabled ||
      Math.abs(this.shadowMat.opacity - opts.contactOpacity) > 1e-4;
    if (
      this.shadowsEnabled === opts.castReceive &&
      !contactChanged
    ) {
      return;
    }
    this.shadowsEnabled = opts.castReceive;
    this.contactShadowsEnabled = opts.contactEnabled;
    this.sphereMesh.castShadow = opts.castReceive;
    this.sphereMesh.receiveShadow = opts.castReceive;
    this.shadowMesh.visible = opts.contactEnabled;
    this.shadowMat.opacity = Math.min(1, Math.max(0, opts.contactOpacity));
  }

  public markShadowMaterialsDirty(): void {
    this.sphereMat.needsUpdate = true;
  }

  public getAgentsReadonly(): readonly AIBallAgent[] {
    return this.agents;
  }

  /** Halves the diameter of every AI ball caught inside a meteor blast zone (clamped >= 2.0u). */
  public applyMeteorImpact(targetDir: Vec3, meteorRadius: number): void {
    for (let i = 0; i < this.agents.length; i++) {
      const ai = this.agents[i];
      if (!ai.alive) continue;
      const blastR = meteorRadius + ai.ballRadius * 0.85;
      const dot = dotVec3(targetDir, ai.dir);
      const chordSq = Math.max(0, 2 - 2 * dot) * PLANET_BASE_RADIUS * PLANET_BASE_RADIUS;
      if (chordSq <= blastR * blastR) {
        if (halveBallDiameter(ai)) {
          ai.radius = terrainRadiusAt(ai.dir.x, ai.dir.y, ai.dir.z) + ai.ballRadius;
        }
      }
    }
  }

  /**
   * Stores authoritative multiplayer server snapshot targets (arriving on 0.2s server ticks)
   * or snaps immediately on match start, letting interpolateServerAgents() glide at 60 FPS.
   */
  public applyServerSnapshots(
    snapshots: { id: number; a: number; dx: number; dy: number; dz: number; br: number; o: number }[],
    dt: number,
  ): void {
    const snapImmediate = dt >= 0.99;
    const count = Math.min(this.agents.length, snapshots.length);
    for (let i = 0; i < count; i++) {
      const ai = this.agents[i];
      const snap = snapshots[i];
      ai.alive = snap.a === 1;
      if (!ai.alive) continue;

      ai.targetDir = { x: snap.dx, y: snap.dy, z: snap.dz };
      ai.targetBallRadius = snap.br;
      ai.collectedOrbs = snap.o;

      if (snapImmediate) {
        ai.dir = { x: snap.dx, y: snap.dy, z: snap.dz };
        ai.ballRadius = snap.br;
        ai.radius = terrainRadiusAt(ai.dir.x, ai.dir.y, ai.dir.z) + ai.ballRadius;
        ai.velTan = { x: 0, y: 0, z: 0 };
      }
    }
  }

  /**
   * Smoothly interpolates multiplayer AI balls every rendered frame between 0.2s server ticks
   * while computing crisp rolling rotation and tangential velocity.
   */
  public interpolateServerAgents(dt: number): void {
    const alpha = Math.min(1, 1 - Math.exp(-12 * Math.max(0.001, dt)));
    for (let i = 0; i < this.agents.length; i++) {
      const ai = this.agents[i];
      if (!ai.alive || !ai.targetDir || ai.targetBallRadius === undefined) continue;

      const oldDir = ai.dir;
      let newDir: Vec3;
      if (dotVec3(oldDir, ai.targetDir) < 0.96) {
        newDir = { ...ai.targetDir };
        ai.ballRadius = ai.targetBallRadius;
      } else {
        const nx = oldDir.x + (ai.targetDir.x - oldDir.x) * alpha;
        const ny = oldDir.y + (ai.targetDir.y - oldDir.y) * alpha;
        const nz = oldDir.z + (ai.targetDir.z - oldDir.z) * alpha;
        const inv = 1 / (Math.hypot(nx, ny, nz) || 1);
        newDir = { x: nx * inv, y: ny * inv, z: nz * inv };
        ai.ballRadius += (ai.targetBallRadius - ai.ballRadius) * alpha;
      }

      ai.radius = terrainRadiusAt(newDir.x, newDir.y, newDir.z) + ai.ballRadius;

      const dispX = (newDir.x - oldDir.x) * ai.radius;
      const dispY = (newDir.y - oldDir.y) * ai.radius;
      const dispZ = (newDir.z - oldDir.z) * ai.radius;
      const dispLen = Math.hypot(dispX, dispY, dispZ);
      if (dispLen > 1e-5 && dt > 1e-4) {
        ai.velTan.x = dispX / dt;
        ai.velTan.y = dispY / dt;
        ai.velTan.z = dispZ / dt;
        this._axis.set(newDir.x, newDir.y, newDir.z).cross(this._pos.set(dispX, dispY, dispZ));
        const axisLen = this._axis.length();
        if (axisLen > 1e-6) {
          this._axis.divideScalar(axisLen);
          this._deltaQ.setFromAxisAngle(this._axis, dispLen / ai.ballRadius);
          ai.rotQuat.premultiply(this._deltaQ).normalize();
        }
      } else {
        ai.velTan.x = 0;
        ai.velTan.y = 0;
        ai.velTan.z = 0;
      }
      ai.dir = newDir;
    }
  }

  public step(
    dt: number,
    elapsedTimeSec: number,
    playerComp: CompetingBall,
    colliderGrid: SpatialColliderGrid,
    orbManager: EnergyOrbManager,
    meteorThreats: readonly MeteorThreatZone[] = [],
  ): AIStepOutput {
    const orbs = orbManager.getOrbsReadonly();
    const smashedTreeIds: number[] = [];
    this.claimedOrbCounts.fill(0);
    this.stepCounter++;

    // 1. Steer and integrate each alive AI ball
    for (let i = 0; i < this.agents.length; i++) {
      const ai = this.agents[i];
      if (!ai.alive) continue;

      if (ai.blacklistTimer > 0) {
        ai.blacklistTimer -= dt;
        if (ai.blacklistTimer <= 0) ai.blacklistOrbIdx = -1;
      }

      const aiMaxSpeed = computeBallMaxSpeed(ai.ballRadius, ai.collectedOrbs, ai.baseSpeed);

      // Stuck detection every 0.65s: compare against expected speed travel (never radius, which broke giant AI)
      ai.progressTimer += dt;
      if (ai.progressTimer >= 0.65) {
        const chordMoved =
          Math.hypot(
            ai.dir.x - ai.checkDir.x,
            ai.dir.y - ai.checkDir.y,
            ai.dir.z - ai.checkDir.z,
          ) * PLANET_BASE_RADIUS;
        if (chordMoved < Math.max(1.2, aiMaxSpeed * 0.14)) {
          ai.escapeTimer = 0.75;
          ai.avoidBias = ai.avoidBias === 1 ? -1 : 1;
          ai.blacklistOrbIdx = ai.targetOrbIdx;
          ai.blacklistTimer = 3.2;
        }
        ai.checkDir = { ...ai.dir };
        ai.progressTimer = 0;
      }

      // Pick goal direction using 2x diameter crush rule & size-scaled hunt/flee awareness:
      // 1. Escape >= 2x larger predator balls (combined weighted flee vector)
      // 2. Hunt >= 2x smaller prey balls within size-scaled hunt zone
      // 3. Harvest orbs using anti-crowding spread
      let goalTan: Vec3 | null = null;
      let hasPredator = false;
      let fleeX = 0;
      let fleeY = 0;
      let fleeZ = 0;

      // Comparable collision awareness (-0.5 big vs -2.0 small every 0.5s)
      let hasBumpDanger = false;
      let bumpFleeX = 0;
      let bumpFleeY = 0;
      let bumpFleeZ = 0;
      let bullyScore = -Infinity;
      let bullyDir: Vec3 | null = null;
      const bullyRadius = 20 + ai.ballRadius * 4.5;
      const bullyMinDot = Math.cos(Math.min(Math.PI * 0.75, bullyRadius / PLANET_BASE_RADIUS));

      // Dodge incoming meteor impact zones
      for (let m = 0; m < meteorThreats.length; m++) {
        const mt = meteorThreats[m];
        const threatR = mt.meteorRadius + ai.ballRadius + 26;
        const threatMinDot = Math.cos(Math.min(Math.PI * 0.85, threatR / PLANET_BASE_RADIUS));
        const md = dotVec3(ai.dir, mt.targetDir);
        if (md > threatMinDot) {
          hasPredator = true;
          const toward = this.tangentToTarget(ai.dir, mt.targetDir);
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

      if (playerComp.alive) {
        const pDot = dotVec3(ai.dir, playerComp.dir);
        if (canAbsorbBall(playerComp.ballRadius, ai.ballRadius)) {
          const fleeR = computeAIFleeRadius(ai.ballRadius, playerComp.ballRadius);
          const fleeMinDot = Math.cos(Math.min(Math.PI * 0.85, fleeR / PLANET_BASE_RADIUS));
          if (pDot > fleeMinDot) {
            hasPredator = true;
            const away = this.tangentToTarget(ai.dir, playerComp.dir);
            const urgency = 1 / Math.max(0.0015, 1 - pDot);
            fleeX -= away.x * urgency;
            fleeY -= away.y * urgency;
            fleeZ -= away.z * urgency;
          }
        } else if (canAbsorbBall(ai.ballRadius, playerComp.ballRadius) && pDot > huntMinDot) {
          const score = pDot + Math.min(0.02, playerComp.collectedOrbs * 0.0005);
          if (score > bestPreyScore) {
            bestPreyScore = score;
            preyDir = playerComp.dir;
          }
        } else {
          const intent = evaluateComparableRivalIntent(ai.ballRadius, playerComp.ballRadius);
          if (intent === 'avoid') {
            const avoidR = 14 + ai.ballRadius * 2.2 + playerComp.ballRadius * 2.2;
            const avoidMinDot = Math.cos(Math.min(Math.PI * 0.75, avoidR / PLANET_BASE_RADIUS));
            if (pDot > avoidMinDot) {
              hasBumpDanger = true;
              const away = this.tangentToTarget(ai.dir, playerComp.dir);
              const urg = 0.8 / Math.max(0.0018, 1 - pDot);
              bumpFleeX -= away.x * urg;
              bumpFleeY -= away.y * urg;
              bumpFleeZ -= away.z * urg;
            }
          } else if (intent === 'bully' && pDot > bullyMinDot && pDot > bullyScore) {
            bullyScore = pDot;
            bullyDir = playerComp.dir;
          }
        }
      }

      for (let j = 0; j < this.agents.length; j++) {
        if (j === i) continue;
        const other = this.agents[j];
        if (!other.alive) continue;
        const d = dotVec3(ai.dir, other.dir);
        if (canAbsorbBall(other.ballRadius, ai.ballRadius)) {
          const fleeR = computeAIFleeRadius(ai.ballRadius, other.ballRadius);
          const fleeAng = Math.min(Math.PI * 0.85, fleeR / PLANET_BASE_RADIUS);
          if (d <= 1 - 0.5 * fleeAng * fleeAng) continue;
          const fleeMinDot = Math.cos(fleeAng);
          if (d > fleeMinDot) {
            hasPredator = true;
            const away = this.tangentToTarget(ai.dir, other.dir);
            const urgency = 1 / Math.max(0.0015, 1 - d);
            fleeX -= away.x * urgency;
            fleeY -= away.y * urgency;
            fleeZ -= away.z * urgency;
          }
        } else if (canAbsorbBall(ai.ballRadius, other.ballRadius)) {
          if (d > huntMinDot) {
            const score = d + Math.min(0.02, other.collectedOrbs * 0.0005);
            if (score > bestPreyScore) {
              bestPreyScore = score;
              preyDir = other.dir;
            }
          }
        } else {
          if (d <= Math.min(bullyMinDot, 0.72)) continue;
          const intent = evaluateComparableRivalIntent(ai.ballRadius, other.ballRadius);
          if (intent === 'avoid') {
            const avoidR = 14 + ai.ballRadius * 2.2 + other.ballRadius * 2.2;
            const avoidAng = Math.min(Math.PI * 0.75, avoidR / PLANET_BASE_RADIUS);
            if (d <= 1 - 0.5 * avoidAng * avoidAng) continue;
            const avoidMinDot = Math.cos(avoidAng);
            if (d > avoidMinDot) {
              hasBumpDanger = true;
              const away = this.tangentToTarget(ai.dir, other.dir);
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

      if (ai.escapeTimer > 0) {
        ai.escapeTimer -= dt;
        const sideVec = normalizeVec3(crossVec3(ai.dir, ai.fwdTan));
        goalTan = normalizeVec3({
          x: -ai.fwdTan.x * 0.35 + sideVec.x * ai.avoidBias * 0.95,
          y: -ai.fwdTan.y * 0.35 + sideVec.y * ai.avoidBias * 0.95,
          z: -ai.fwdTan.z * 0.35 + sideVec.z * ai.avoidBias * 0.95,
        });
      } else if (hasPredator && Math.hypot(fleeX, fleeY, fleeZ) > 1e-5) {
        const radDot = fleeX * ai.dir.x + fleeY * ai.dir.y + fleeZ * ai.dir.z;
        goalTan = normalizeVec3({
          x: fleeX - radDot * ai.dir.x,
          y: fleeY - radDot * ai.dir.y,
          z: fleeZ - radDot * ai.dir.z,
        });
      } else if (preyDir) {
        goalTan = this.tangentToTarget(ai.dir, preyDir);
      } else if (hasBumpDanger && Math.hypot(bumpFleeX, bumpFleeY, bumpFleeZ) > 1e-5) {
        const radDot = bumpFleeX * ai.dir.x + bumpFleeY * ai.dir.y + bumpFleeZ * ai.dir.z;
        goalTan = normalizeVec3({
          x: bumpFleeX - radDot * ai.dir.x,
          y: bumpFleeY - radDot * ai.dir.y,
          z: bumpFleeZ - radDot * ai.dir.z,
        });
      } else if (bullyDir) {
        goalTan = this.tangentToTarget(ai.dir, bullyDir);
      } else {
        // Stagger full 500-orb scan across 6 steps per AI to eliminate per-substep O(50*500) spikes
        let bestIdx = ai.targetOrbIdx;
        const needRescan =
          bestIdx < 0 ||
          bestIdx >= orbs.length ||
          bestIdx === ai.blacklistOrbIdx ||
          (this.stepCounter + i) % 6 === 0;
        if (needRescan) {
          let bestScore = -Infinity;
          for (let k = 0; k < orbs.length; k++) {
            if (k === ai.blacklistOrbIdx) continue;
            const od = orbs[k].dir;
            const d = ai.dir.x * od.x + ai.dir.y * od.y + ai.dir.z * od.z;
            const claims = this.claimedOrbCounts[k];
            const penalty = d > 0.9994 ? 0 : claims * 0.0032;
            const score = d - penalty;
            if (score > bestScore) {
              bestScore = score;
              bestIdx = k;
            }
          }
          ai.targetOrbIdx = bestIdx;
        }
        this.claimedOrbCounts[bestIdx]++;
        goalTan = this.tangentToTarget(ai.dir, orbs[bestIdx].dir);
      }

      // Proportional interception steering cancels lateral orbiting velocity around orbs & prey
      const effMaxSpeed = hasPredator ? aiMaxSpeed * 0.94 : aiMaxSpeed;
      const desiredVx = goalTan.x * effMaxSpeed;
      const desiredVy = goalTan.y * effMaxSpeed;
      const desiredVz = goalTan.z * effMaxSpeed;
      const intercept = normalizeVec3({
        x: desiredVx - ai.velTan.x * 0.38,
        y: desiredVy - ai.velTan.y * 0.38,
        z: desiredVz - ai.velTan.z * 0.38,
      });

      // Multi-corridor whisker pathfinding aware of >= 2x height smashing rule
      const aiQueryRing = Math.min(4, Math.max(1, Math.ceil((ai.ballRadius + 42) / 56)));
      const aiPlantRing = Math.min(aiQueryRing, Math.max(1, Math.ceil((ai.ballRadius + 12) / 56)));
      colliderGrid.queryNearby(ai.dir, this.nearbyScratch, aiQueryRing, aiPlantRing);
      const steerDir = computeAISmartSteer(
        ai.dir,
        ai.radius - ai.ballRadius,
        ai.ballRadius,
        ai.velTan,
        intercept,
        this.nearbyScratch,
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
      const dispX = vx * dt;
      const dispY = vy * dt;
      const dispZ = vz * dt;
      const arcDist = Math.hypot(dispX, dispY, dispZ);

      let newDir = oldDir;
      let newVelTan: Vec3 = { x: vx, y: vy, z: vz };
      if (arcDist > 1e-6) {
        newDir = normalizeVec3({
          x: oldDir.x * curR + dispX,
          y: oldDir.y * curR + dispY,
          z: oldDir.z * curR + dispZ,
        });
        const vLen = Math.hypot(vx, vy, vz);
        if (vLen > 1e-6) {
          const tv = parallelTransport(
            { x: vx / vLen, y: vy / vLen, z: vz / vLen },
            oldDir,
            newDir,
          );
          newVelTan = { x: tv.x * vLen, y: tv.y * vLen, z: tv.z * vLen };
        }
        ai.fwdTan = parallelTransport(ai.fwdTan, oldDir, newDir);
      }

      if (this.nearbyScratch.length > 0) {
        const colRes = resolveObstacleCollisions(
          newDir,
          curR,
          ai.ballRadius,
          newVelTan,
          this.nearbyScratch,
          smashedTreeIds,
        );
        newDir = colRes.dir;
        newVelTan = colRes.velTan;
      }

      const finalDispX = (newDir.x - oldDir.x) * curR;
      const finalDispY = (newDir.y - oldDir.y) * curR;
      const finalDispZ = (newDir.z - oldDir.z) * curR;
      const finalDispLen = Math.hypot(finalDispX, finalDispY, finalDispZ);
      if (finalDispLen > 1e-6) {
        this._axis
          .set(newDir.x, newDir.y, newDir.z)
          .cross(this._pos.set(finalDispX, finalDispY, finalDispZ));
        const axisLen = this._axis.length();
        if (axisLen > 1e-6) {
          this._axis.divideScalar(axisLen);
          this._deltaQ.setFromAxisAngle(this._axis, finalDispLen / ai.ballRadius);
          ai.rotQuat.premultiply(this._deltaQ).normalize();
        }
      }

      ai.dir = newDir;
      ai.velTan = newVelTan;
      ai.radius = terrainRadiusAt(newDir.x, newDir.y, newDir.z) + ai.ballRadius;

      // Orb collection & growth
      const orbsGot = orbManager.tryCollectForBall(
        ai.dir,
        ai.radius,
        ai.ballRadius,
        colliderGrid,
        false,
      );
      if (orbsGot > 0) {
        ai.collectedOrbs += orbsGot;
        ai.ballRadius = applyOrbGrowth(ai.ballRadius, orbsGot);
        ai.radius = terrainRadiusAt(ai.dir.x, ai.dir.y, ai.dir.z) + ai.ballRadius;
      }
    }

    // 2. Ball-vs-Ball collisions, 0.5s chip-down (-0.5 big / -2.0 small), & 2x absorption across AI pairs
    for (let i = 0; i < this.agents.length; i++) {
      const a = this.agents[i];
      if (!a.alive) continue;
      for (let j = i + 1; j < this.agents.length; j++) {
        const b = this.agents[j];
        if (!b.alive) continue;
        const avgR = (a.radius + b.radius) * 0.5;
        const sep = a.ballRadius + b.ballRadius;
        const dot = a.dir.x * b.dir.x + a.dir.y * b.dir.y + a.dir.z * b.dir.z;
        if ((2 - 2 * dot) * avgR * avgR >= sep * sep) continue;
        const res = resolveBallPairInteraction(a, b);
        if (res.collided) {
          if (!res.absorbed) {
            applyCollisionDiameterLoss(a, b, elapsedTimeSec, this.pairChipTimes);
          }
          a.radius = terrainRadiusAt(a.dir.x, a.dir.y, a.dir.z) + a.ballRadius;
          b.radius = terrainRadiusAt(b.dir.x, b.dir.y, b.dir.z) + b.ballRadius;
        }
      }
    }

    // 3. Player vs AI balls interaction (with 0.5s collision diameter loss on comparable collisions)
    let playerAbsorbedCount = 0;
    let playerOrbGainedFromEat = 0;
    let playerWasEaten = false;
    let playerCollidedWithAI = false;
    let playerChipped = false;

    if (playerComp.alive) {
      for (let i = 0; i < this.agents.length; i++) {
        const ai = this.agents[i];
        if (!ai.alive) continue;
        const avgR = (playerComp.radius + ai.radius) * 0.5;
        const sep = playerComp.ballRadius + ai.ballRadius;
        const dot =
          playerComp.dir.x * ai.dir.x +
          playerComp.dir.y * ai.dir.y +
          playerComp.dir.z * ai.dir.z;
        if ((2 - 2 * dot) * avgR * avgR >= sep * sep) continue;

        const res = resolveBallPairInteraction(playerComp, ai);
        if (res.collided) {
          playerCollidedWithAI = true;
          if (res.absorbed) {
            if (res.winnerIndex === 0) {
              playerAbsorbedCount++;
              playerOrbGainedFromEat += res.gainedOrbs;
              playerComp.radius =
                terrainRadiusAt(playerComp.dir.x, playerComp.dir.y, playerComp.dir.z) +
                playerComp.ballRadius;
              orbManager.emitBurstSparks(
                ai.dir.x * ai.radius,
                ai.dir.y * ai.radius,
                ai.dir.z * ai.radius,
                ai.dir,
              );
            } else if (res.winnerIndex === 1) {
              playerWasEaten = true;
              break;
            }
          } else {
            const chip = applyCollisionDiameterLoss(playerComp, ai, elapsedTimeSec, this.pairChipTimes);
            if (chip.triggered && chip.lossDiamA > 0) {
              playerChipped = true;
            }
            ai.radius = terrainRadiusAt(ai.dir.x, ai.dir.y, ai.dir.z) + ai.ballRadius;
          }
        }
      }
    }

    return {
      playerAbsorbedCount,
      playerOrbGainedFromEat,
      playerWasEaten,
      playerCollidedWithAI,
      playerChipped,
      smashedTreeIds,
    };
  }

  public syncMeshes(camUnitDir?: Vec3, camDistFromCenter?: number): void {
    const updateShadows = this.contactShadowsEnabled;
    const minDot =
      camUnitDir && camDistFromCenter
        ? Math.max(-0.9, PLANET_BASE_RADIUS / Math.max(PLANET_BASE_RADIUS + 5, camDistFromCenter) - 0.45)
        : -2.0;

    const colorArr = this.sphereMesh.instanceColor
      ? (this.sphereMesh.instanceColor.array as Float32Array)
      : null;
    let visCount = 0;
    let colorsDirty = false;

    for (let i = 0; i < this.agents.length; i++) {
      const ai = this.agents[i];
      if (!ai.alive) continue;
      let dot = 1.0;
      if (camUnitDir) {
        dot = ai.dir.x * camUnitDir.x + ai.dir.y * camUnitDir.y + ai.dir.z * camUnitDir.z;
        if (dot < minDot) continue;
      }

      this._pos.set(ai.dir.x, ai.dir.y, ai.dir.z).multiplyScalar(ai.radius);
      this._scale.setScalar(ai.ballRadius);
      this._mat4.compose(this._pos, ai.rotQuat, this._scale);
      this.sphereMesh.setMatrixAt(visCount, this._mat4);

      if (colorArr && this.lastVisibleAgentIdx[visCount] !== i) {
        this.lastVisibleAgentIdx[visCount] = i;
        colorsDirty = true;
        colorArr[visCount * 3 + 0] = this.baseColors[i * 3 + 0];
        colorArr[visCount * 3 + 1] = this.baseColors[i * 3 + 1];
        colorArr[visCount * 3 + 2] = this.baseColors[i * 3 + 2];
      }

      if (updateShadows) {
        const groundR = ai.radius - ai.ballRadius;
        const sn =
          !camUnitDir || dot > Math.max(minDot + 0.15, 0.96)
            ? terrainNormalAt(ai.dir.x, ai.dir.y, ai.dir.z)
            : ai.dir;
        this._up.set(sn.x, sn.y, sn.z);
        this._pos.set(ai.dir.x, ai.dir.y, ai.dir.z).multiplyScalar(groundR).addScaledVector(this._up, 0.04);
        this._quat.setFromUnitVectors(this._zAxis, this._up);
        this._scale.setScalar(ai.ballRadius);
        this._mat4.compose(this._pos, this._quat, this._scale);
        this.shadowMesh.setMatrixAt(visCount, this._mat4);
      }

      visCount++;
    }

    if (visCount !== this.lastVisCount) {
      this.lastVisCount = visCount;
      colorsDirty = true;
    }
    this.sphereMesh.count = visCount;
    if (visCount > 0) {
      this.sphereMesh.instanceMatrix.clearUpdateRanges();
      this.sphereMesh.instanceMatrix.addUpdateRange(0, visCount * 16);
      this.sphereMesh.instanceMatrix.needsUpdate = true;
      if (this.sphereMesh.instanceColor && colorsDirty) {
        this.sphereMesh.instanceColor.clearUpdateRanges();
        this.sphereMesh.instanceColor.addUpdateRange(0, visCount * 3);
        this.sphereMesh.instanceColor.needsUpdate = true;
      }
    }
    this.shadowMesh.count = updateShadows ? visCount : 0;
    if (updateShadows && visCount > 0) {
      this.shadowMesh.instanceMatrix.clearUpdateRanges();
      this.shadowMesh.instanceMatrix.addUpdateRange(0, visCount * 16);
      this.shadowMesh.instanceMatrix.needsUpdate = true;
    }
  }

  public dispose(): void {
    this.soilTex.dispose();
    this.soilBump.dispose();
    this.sphereGeo.dispose();
    this.sphereMat.dispose();
    this.shadowTex.dispose();
    this.shadowGeo.dispose();
    this.shadowMat.dispose();
  }
}
