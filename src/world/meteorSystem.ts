import * as THREE from 'three';
import {
  BALL_RADIUS_UNITS,
  METEOR_FALL_DURATION_SEC,
  PLANET_BASE_RADIUS,
} from './constants';
import {
  computeMeteorSkyStartPos,
  dotVec3,
  normalizeVec3,
  terrainNormalAt,
  terrainRadiusAt,
  Vec3,
} from './terrainMath';

const MAX_ACTIVE_METEORS = 12;
const MAX_SHOCKWAVES = 12;
const MAX_SPARKS = 140;

export interface MeteorThreatZone {
  id: number;
  targetDir: Vec3;
  meteorRadius: number;
}

export interface MeteorImpactEvent {
  id: number;
  targetDir: Vec3;
  targetPos: Vec3;
  meteorRadius: number;
}

interface ActiveMeteor {
  active: boolean;
  id: number;
  targetDir: Vec3;
  targetGroundR: number;
  targetPos: THREE.Vector3;
  startPos: THREE.Vector3;
  curPos: THREE.Vector3;
  surfaceNormal: THREE.Vector3;
  meteorRadius: number;
  age: number;
  fallDuration: number;
  spinAxis: THREE.Vector3;
  impacted: boolean;
  networkControlled: boolean;
}

interface ShockwaveEffect {
  active: boolean;
  age: number;
  duration: number;
  pos: THREE.Vector3;
  normal: THREE.Vector3;
  maxRadius: number;
}

interface MeteorSpark {
  active: boolean;
  age: number;
  life: number;
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  scale: number;
}


export class MeteorSystem {
  public readonly group = new THREE.Group();

  private readonly bodyGeo: THREE.BufferGeometry;
  private readonly bodyMat: THREE.MeshStandardMaterial;
  private readonly bodyMesh: THREE.InstancedMesh;

  private readonly glowGeo: THREE.SphereGeometry;
  private readonly glowMat: THREE.MeshBasicMaterial;
  private readonly glowMesh: THREE.InstancedMesh;

  private readonly tailGeo: THREE.ConeGeometry;
  private readonly tailMat: THREE.MeshBasicMaterial;
  private readonly tailMesh: THREE.InstancedMesh;

  private readonly ringGeo: THREE.RingGeometry;
  private readonly ringMat: THREE.MeshBasicMaterial;
  private readonly ringMesh: THREE.InstancedMesh;

  private readonly waveGeo: THREE.RingGeometry;
  private readonly waveMat: THREE.MeshBasicMaterial;
  private readonly waveMesh: THREE.InstancedMesh;

  private readonly sparkGeo: THREE.IcosahedronGeometry;
  private readonly sparkMat: THREE.MeshBasicMaterial;
  private readonly sparkMesh: THREE.InstancedMesh;

  private readonly meteors: ActiveMeteor[] = [];
  private readonly waves: ShockwaveEffect[] = [];
  private readonly sparks: MeteorSpark[] = [];
  private readonly threatsScratch: MeteorThreatZone[] = [];
  private readonly impactedScratch: MeteorImpactEvent[] = [];

  private sparkCursor = 0;
  private waveCursor = 0;
  private sparkSpawnAcc = 0;

  private readonly _mat4 = new THREE.Matrix4();
  private readonly _zeroMat = new THREE.Matrix4().makeScale(0, 0, 0);
  private readonly _quat = new THREE.Quaternion();
  private readonly _scale = new THREE.Vector3();
  private readonly _pos = new THREE.Vector3();
  private readonly _tmp = new THREE.Vector3();
  private readonly _zAxis = new THREE.Vector3(0, 0, 1);
  private readonly _color = new THREE.Color();

  constructor() {
    // Smooth round molten meteor sphere
    this.bodyGeo = new THREE.SphereGeometry(1.0, 24, 18);

    this.bodyMat = new THREE.MeshStandardMaterial({
      color: 0x3b1e16,
      emissive: 0xff4500,
      emissiveIntensity: 1.45,
      roughness: 0.85,
      metalness: 0.08,
    });
    this.bodyMesh = new THREE.InstancedMesh(this.bodyGeo, this.bodyMat, MAX_ACTIVE_METEORS);
    this.bodyMesh.frustumCulled = false;

    this.glowGeo = new THREE.SphereGeometry(1.26, 20, 14);
    this.glowMat = new THREE.MeshBasicMaterial({
      color: 0xff6b1a,
      transparent: true,
      opacity: 0.42,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.glowMesh = new THREE.InstancedMesh(this.glowGeo, this.glowMat, MAX_ACTIVE_METEORS);
    this.glowMesh.frustumCulled = false;
    this.glowMesh.renderOrder = 1;

    this.tailGeo = new THREE.ConeGeometry(0.95, 5.4, 12, 1, true);
    this.tailGeo.translate(0, 2.7, 0); // base at meteor center, tip pointing along +Y
    this.tailMat = new THREE.MeshBasicMaterial({
      color: 0xff5a1f,
      transparent: true,
      opacity: 0.38,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    this.tailMesh = new THREE.InstancedMesh(this.tailGeo, this.tailMat, MAX_ACTIVE_METEORS);
    this.tailMesh.frustumCulled = false;
    this.tailMesh.renderOrder = 1;

    this.ringGeo = new THREE.RingGeometry(0.86, 1.0, 36);
    this.ringMat = new THREE.MeshBasicMaterial({
      color: 0xff4422,
      transparent: true,
      opacity: 0.68,
      side: THREE.DoubleSide,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -2,
      polygonOffsetUnits: -2,
    });
    this.ringMesh = new THREE.InstancedMesh(this.ringGeo, this.ringMat, MAX_ACTIVE_METEORS);
    this.ringMesh.frustumCulled = false;
    this.ringMesh.renderOrder = 3;

    this.waveGeo = new THREE.RingGeometry(0.72, 1.0, 36);
    this.waveMat = new THREE.MeshBasicMaterial({
      color: 0xff8a2b,
      transparent: true,
      opacity: 0.75,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    this.waveMesh = new THREE.InstancedMesh(this.waveGeo, this.waveMat, MAX_SHOCKWAVES);
    this.waveMesh.frustumCulled = false;
    this.waveMesh.renderOrder = 4;

    this.sparkGeo = new THREE.IcosahedronGeometry(0.28, 0);
    this.sparkMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.9,
    });
    this.sparkMesh = new THREE.InstancedMesh(this.sparkGeo, this.sparkMat, MAX_SPARKS);
    this.sparkMesh.frustumCulled = false;
    this.sparkMesh.renderOrder = 1;

    for (let i = 0; i < MAX_ACTIVE_METEORS; i++) {
      this.meteors.push({
        active: false,
        id: 0,
        targetDir: { x: 0, y: 1, z: 0 },
        targetGroundR: PLANET_BASE_RADIUS,
        targetPos: new THREE.Vector3(),
        startPos: new THREE.Vector3(),
        curPos: new THREE.Vector3(),
        surfaceNormal: new THREE.Vector3(0, 1, 0),
        meteorRadius: BALL_RADIUS_UNITS,
        age: 0,
        fallDuration: METEOR_FALL_DURATION_SEC,
        spinAxis: new THREE.Vector3(1, 0.5, 0.3).normalize(),
        impacted: false,
        networkControlled: false,
      });
      this.bodyMesh.setMatrixAt(i, this._zeroMat);
      this.glowMesh.setMatrixAt(i, this._zeroMat);
      this.tailMesh.setMatrixAt(i, this._zeroMat);
      this.ringMesh.setMatrixAt(i, this._zeroMat);
    }
    for (let i = 0; i < MAX_SHOCKWAVES; i++) {
      this.waves.push({
        active: false,
        age: 0,
        duration: 1.35,
        pos: new THREE.Vector3(),
        normal: new THREE.Vector3(0, 1, 0),
        maxRadius: 10,
      });
      this.waveMesh.setMatrixAt(i, this._zeroMat);
    }
    for (let i = 0; i < MAX_SPARKS; i++) {
      this.sparks.push({
        active: false,
        age: 0,
        life: 0.6,
        pos: new THREE.Vector3(),
        vel: new THREE.Vector3(),
        scale: 1,
      });
      this.sparkMesh.setMatrixAt(i, this._zeroMat);
      this.sparkMesh.setColorAt(i, this._color.setHex(0xff7722));
    }

    this.group.add(this.bodyMesh);
    this.group.add(this.glowMesh);
    this.group.add(this.tailMesh);
    this.group.add(this.ringMesh);
    this.group.add(this.waveMesh);
    this.group.add(this.sparkMesh);
  }

  public reset(): void {
    for (let i = 0; i < MAX_ACTIVE_METEORS; i++) {
      this.meteors[i].active = false;
      this.bodyMesh.setMatrixAt(i, this._zeroMat);
      this.glowMesh.setMatrixAt(i, this._zeroMat);
      this.tailMesh.setMatrixAt(i, this._zeroMat);
      this.ringMesh.setMatrixAt(i, this._zeroMat);
    }
    for (let i = 0; i < MAX_SHOCKWAVES; i++) {
      this.waves[i].active = false;
      this.waveMesh.setMatrixAt(i, this._zeroMat);
    }
    for (let i = 0; i < MAX_SPARKS; i++) {
      this.sparks[i].active = false;
      this.sparkMesh.setMatrixAt(i, this._zeroMat);
    }
    this.bodyMesh.instanceMatrix.needsUpdate = true;
    this.glowMesh.instanceMatrix.needsUpdate = true;
    this.tailMesh.instanceMatrix.needsUpdate = true;
    this.ringMesh.instanceMatrix.needsUpdate = true;
    this.waveMesh.instanceMatrix.needsUpdate = true;
    this.sparkMesh.instanceMatrix.needsUpdate = true;
  }

  public spawnMeteor(
    id: number,
    targetDir: Vec3,
    meteorRadius: number,
    fallDuration = METEOR_FALL_DURATION_SEC,
    startPosOverride?: Vec3,
    networkControlled = false,
  ): void {
    let slot = this.meteors.find((m) => !m.active);
    if (!slot) {
      slot = this.meteors[0];
    }
    const groundR = terrainRadiusAt(targetDir.x, targetDir.y, targetDir.z);
    const sn = terrainNormalAt(targetDir.x, targetDir.y, targetDir.z);
    const start = startPosOverride ?? computeMeteorSkyStartPos(targetDir, meteorRadius);

    slot.active = true;
    slot.id = id;
    slot.targetDir = normalizeVec3(targetDir);
    slot.targetGroundR = groundR;
    slot.targetPos.set(
      slot.targetDir.x * groundR,
      slot.targetDir.y * groundR,
      slot.targetDir.z * groundR,
    );
    slot.startPos.set(start.x, start.y, start.z);
    slot.curPos.copy(slot.startPos);
    slot.surfaceNormal.set(sn.x, sn.y, sn.z);
    slot.meteorRadius = Math.max(BALL_RADIUS_UNITS, meteorRadius);
    slot.age = 0;
    slot.fallDuration = Math.max(0.25, fallDuration);
    slot.spinAxis.set(Math.sin(id * 2.1), Math.cos(id * 1.7), Math.sin(id * 3.3)).normalize();
    slot.impacted = false;
    slot.networkControlled = networkControlled;
  }

  public triggerImpactVisualOnly(
    meteorId: number | undefined,
    targetDir: Vec3,
    meteorRadius: number,
  ): void {
    if (meteorId !== undefined) {
      for (let i = 0; i < this.meteors.length; i++) {
        const m = this.meteors[i];
        if (m.active && m.id === meteorId) {
          m.active = false;
          m.impacted = true;
          break;
        }
      }
    }
    const norm = normalizeVec3(targetDir);
    const groundR = terrainRadiusAt(norm.x, norm.y, norm.z);
    const sn = terrainNormalAt(norm.x, norm.y, norm.z);
    const pos = new THREE.Vector3(norm.x * groundR, norm.y * groundR, norm.z * groundR);
    const normal = new THREE.Vector3(sn.x, sn.y, sn.z);
    this.emitImpactBurst(pos, normal, Math.max(BALL_RADIUS_UNITS, meteorRadius));
  }

  private emitImpactBurst(pos: THREE.Vector3, normal: THREE.Vector3, meteorRadius: number): void {
    const wave = this.waves[this.waveCursor];
    this.waveCursor = (this.waveCursor + 1) % MAX_SHOCKWAVES;
    wave.active = true;
    wave.age = 0;
    wave.duration = 1.35;
    wave.pos.copy(pos).addScaledVector(normal, 0.35);
    wave.normal.copy(normal);
    wave.maxRadius = meteorRadius * 2.4 + 6;

    const burstCount = Math.min(28, 12 + Math.floor(meteorRadius * 0.6));
    for (let k = 0; k < burstCount; k++) {
      const sp = this.sparks[this.sparkCursor];
      this.sparkCursor = (this.sparkCursor + 1) % MAX_SPARKS;
      sp.active = true;
      sp.age = 0;
      sp.life = 0.55 + Math.random() * 0.55;
      sp.pos.copy(pos).addScaledVector(normal, 0.5);
      const speedScale = 14 + Math.min(48, meteorRadius * 1.4) + Math.random() * 14;
      sp.vel
        .set(Math.random() - 0.5, Math.random() - 0.5, Math.random() - 0.5)
        .normalize()
        .multiplyScalar(speedScale)
        .addScaledVector(normal, speedScale * 0.65);
      sp.scale = Math.min(4.8, 0.8 + meteorRadius * 0.14);
      this.sparkMesh.setColorAt(
        this.sparkCursor === 0 ? MAX_SPARKS - 1 : this.sparkCursor - 1,
        this._color.setHex(k % 3 === 0 ? 0xffdd55 : k % 2 === 0 ? 0xff5511 : 0xff8822),
      );
    }
    if (this.sparkMesh.instanceColor) {
      this.sparkMesh.instanceColor.needsUpdate = true;
    }
  }

  public getActiveMeteorThreats(): readonly MeteorThreatZone[] {
    this.threatsScratch.length = 0;
    for (let i = 0; i < this.meteors.length; i++) {
      const m = this.meteors[i];
      if (m.active && !m.impacted) {
        this.threatsScratch.push({
          id: m.id,
          targetDir: m.targetDir,
          meteorRadius: m.meteorRadius,
        });
      }
    }
    return this.threatsScratch;
  }

  public getActiveMeteorCount(): number {
    let count = 0;
    for (let i = 0; i < this.meteors.length; i++) {
      if (this.meteors[i].active) count++;
    }
    return count;
  }

  public update(dt: number, elapsedTime: number): readonly MeteorImpactEvent[] {
    this.impactedScratch.length = 0;
    this.sparkSpawnAcc += dt * 42;

    for (let i = 0; i < this.meteors.length; i++) {
      const m = this.meteors[i];
      if (!m.active) {
        this.bodyMesh.setMatrixAt(i, this._zeroMat);
        this.glowMesh.setMatrixAt(i, this._zeroMat);
        this.tailMesh.setMatrixAt(i, this._zeroMat);
        this.ringMesh.setMatrixAt(i, this._zeroMat);
        continue;
      }

      m.age += dt;
      const tRaw = Math.min(1, m.age / m.fallDuration);
      // Accelerating gravity fall curve
      const fallFrac = tRaw * (0.25 + 0.75 * tRaw);
      m.curPos.lerpVectors(m.startPos, m.targetPos, fallFrac);

      // Trail sparks behind falling meteor
      if (tRaw < 0.98 && this.sparkSpawnAcc >= 1) {
        this.sparkSpawnAcc -= 1;
        const sp = this.sparks[this.sparkCursor];
        const idxWritten = this.sparkCursor;
        this.sparkCursor = (this.sparkCursor + 1) % MAX_SPARKS;
        sp.active = true;
        sp.age = 0;
        sp.life = 0.4 + Math.random() * 0.28;
        sp.pos.copy(m.curPos);
        this._tmp.subVectors(m.startPos, m.targetPos).normalize();
        sp.vel
          .copy(this._tmp)
          .multiplyScalar(18 + Math.random() * 14)
          .addScaledVector(
            this._pos.set(Math.random() - 0.5, Math.random() - 0.5, Math.random() - 0.5),
            6 + m.meteorRadius * 0.35,
          );
        sp.scale = Math.min(3.8, 0.7 + m.meteorRadius * 0.12);
        this.sparkMesh.setColorAt(
          idxWritten,
          this._color.setHex(Math.random() < 0.45 ? 0xffbb33 : 0xff4500),
        );
        if (this.sparkMesh.instanceColor) {
          this.sparkMesh.instanceColor.needsUpdate = true;
        }
      }

      if (m.age >= m.fallDuration && !m.networkControlled) {
        m.active = false;
        m.impacted = true;
        this.emitImpactBurst(m.targetPos, m.surfaceNormal, m.meteorRadius);
        this.impactedScratch.push({
          id: m.id,
          targetDir: m.targetDir,
          targetPos: { x: m.targetPos.x, y: m.targetPos.y, z: m.targetPos.z },
          meteorRadius: m.meteorRadius,
        });
        this.bodyMesh.setMatrixAt(i, this._zeroMat);
        this.glowMesh.setMatrixAt(i, this._zeroMat);
        this.tailMesh.setMatrixAt(i, this._zeroMat);
        this.ringMesh.setMatrixAt(i, this._zeroMat);
        continue;
      }

      // Render molten meteor body + outer flame shell + atmospheric tail wake
      this._quat.setFromAxisAngle(m.spinAxis, m.age * 7.5);
      this._scale.setScalar(m.meteorRadius);
      this._mat4.compose(m.curPos, this._quat, this._scale);
      this.bodyMesh.setMatrixAt(i, this._mat4);

      const pulse = 1 + Math.sin(elapsedTime * 18 + i) * 0.08;
      this._scale.setScalar(m.meteorRadius * pulse);
      this._mat4.compose(m.curPos, this._quat, this._scale);
      this.glowMesh.setMatrixAt(i, this._mat4);

      this._tmp.subVectors(m.startPos, m.targetPos).normalize();
      this._quat.setFromUnitVectors(this._pos.set(0, 1, 0), this._tmp);
      this._scale.set(m.meteorRadius, m.meteorRadius * (0.85 + 0.35 * tRaw), m.meteorRadius);
      this._mat4.compose(m.curPos, this._quat, this._scale);
      this.tailMesh.setMatrixAt(i, this._mat4);

      // Ground target warning ring lifted cleanly above hilly curvature
      this._quat.setFromUnitVectors(this._zAxis, m.surfaceNormal);
      this._pos.copy(m.targetPos).addScaledVector(m.surfaceNormal, Math.min(2.6, 0.65 + m.meteorRadius * 0.06));
      const ringPulse = (0.94 + Math.sin(elapsedTime * 14) * 0.06) * (m.meteorRadius * 1.15);
      this._scale.setScalar(ringPulse);
      this._mat4.compose(this._pos, this._quat, this._scale);
      this.ringMesh.setMatrixAt(i, this._mat4);
    }
    this.bodyMesh.instanceMatrix.needsUpdate = true;
    this.glowMesh.instanceMatrix.needsUpdate = true;
    this.tailMesh.instanceMatrix.needsUpdate = true;
    this.ringMesh.instanceMatrix.needsUpdate = true;

    // Update crater shockwaves
    let wavesDirty = false;
    for (let i = 0; i < this.waves.length; i++) {
      const w = this.waves[i];
      if (!w.active) continue;
      wavesDirty = true;
      w.age += dt;
      if (w.age >= w.duration) {
        w.active = false;
        this.waveMesh.setMatrixAt(i, this._zeroMat);
      } else {
        const p = w.age / w.duration;
        const r = Math.max(0.5, w.maxRadius * (0.2 + 0.8 * Math.sqrt(p)));
        this._quat.setFromUnitVectors(this._zAxis, w.normal);
        this._scale.setScalar(r);
        this._mat4.compose(w.pos, this._quat, this._scale);
        this.waveMesh.setMatrixAt(i, this._mat4);
      }
    }
    if (wavesDirty) {
      this.waveMesh.instanceMatrix.needsUpdate = true;
    }

    // Update fiery sparks
    let sparksDirty = false;
    for (let i = 0; i < this.sparks.length; i++) {
      const sp = this.sparks[i];
      if (!sp.active) continue;
      sparksDirty = true;
      sp.age += dt;
      if (sp.age >= sp.life) {
        sp.active = false;
        this.sparkMesh.setMatrixAt(i, this._zeroMat);
      } else {
        sp.pos.addScaledVector(sp.vel, dt);
        this._tmp.copy(sp.pos).normalize();
        sp.vel.addScaledVector(this._tmp, -24 * dt);
        const fade = Math.max(0.05, 1 - sp.age / sp.life);
        this._quat.identity();
        this._scale.setScalar(sp.scale * fade);
        this._mat4.compose(sp.pos, this._quat, this._scale);
        this.sparkMesh.setMatrixAt(i, this._mat4);
      }
    }
    if (sparksDirty) {
      this.sparkMesh.instanceMatrix.needsUpdate = true;
    }

    if (this.sparkSpawnAcc > 4) this.sparkSpawnAcc = 4;
    return this.impactedScratch;
  }

  public dispose(): void {
    this.bodyGeo.dispose();
    this.bodyMat.dispose();
    this.glowGeo.dispose();
    this.glowMat.dispose();
    this.tailGeo.dispose();
    this.tailMat.dispose();
    this.ringGeo.dispose();
    this.ringMat.dispose();
    this.waveGeo.dispose();
    this.waveMat.dispose();
    this.sparkGeo.dispose();
    this.sparkMat.dispose();
  }
}

export function isInsideMeteorBlast(
  targetDir: Vec3,
  entityDir: Vec3,
  blastRadius: number,
  surfaceRadius = PLANET_BASE_RADIUS,
): boolean {
  const d = dotVec3(targetDir, entityDir);
  const chordSq = Math.max(0, 2 - 2 * d) * surfaceRadius * surfaceRadius;
  return chordSq <= blastRadius * blastRadius;
}
