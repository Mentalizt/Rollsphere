import * as THREE from 'three';
import { PLANET_BASE_RADIUS } from './constants';
import {
  computeRainCeilingHeight,
  crossVec3,
  dotVec3,
  getStormDirForMinute,
  normalizeVec3,
  terrainNormalAt,
  terrainRadiusAt,
  Vec3,
} from './terrainMath';

function seededRandom(seed: number): () => number {
  let s = seed % 2147483647;
  if (s <= 0) s += 2147483646;
  return () => {
    s = (s * 16807) % 2147483647;
    return (s - 1) / 2147483646;
  };
}

const RAIN_DROP_COUNT = 6500;
const SPLASH_COUNT = 220;

/** Localized storm cell width (3x expanded to 840 units across) */
export const STORM_ZONE_DIR: Vec3 = getStormDirForMinute(0);
export const STORM_ZONE_WIDTH = 840.0;

interface StationarySplash {
  active: boolean;
  age: number;
  life: number;
  worldPos: THREE.Vector3;
  worldQuat: THREE.Quaternion;
  baseRadius: number;
}

export interface RainUpdateResult {
  globalIntensity: number;
  localIntensity: number;
  ceilingHeight: number;
}

/**
 * 3D volumetric localized rainstorm system:
 * - Anchored permanently at a fixed coordinate region on the planet (`STORM_ZONE_DIR`),
 *   completely independent of player or camera position.
 * - Falling altitude (`computeRainCeilingHeight(maxBallRadius)`) scales dynamically with
 *   the largest ball on the map so rain always starts above even giant spheres.
 * - Thin, semi-transparent rain streaks + ground splashes inside the fixed storm zone.
 */
export class RainSystem {
  public readonly group = new THREE.Group();
  public readonly stormDir: Vec3 = { ...STORM_ZONE_DIR };

  private readonly streakGeo: THREE.PlaneGeometry;
  private readonly streakMat: THREE.ShaderMaterial;
  private readonly streakMesh: THREE.InstancedMesh;

  private readonly splashGeo: THREE.RingGeometry;
  private readonly splashMat: THREE.MeshBasicMaterial;
  private readonly splashMesh: THREE.InstancedMesh;
  private readonly splashes: StationarySplash[] = [];

  private currentIntensity = 0;
  private currentLocalIntensity = 0;
  private currentCeilingHeight = computeRainCeilingHeight(1);
  private currentMinuteSlot = 0;
  private debugOverride: number | null = null;
  private rng = seededRandom(8819);

  private readonly _anchorGroup = new THREE.Group();
  private readonly _up = new THREE.Vector3();
  private readonly _fwd = new THREE.Vector3();
  private readonly _negFwd = new THREE.Vector3();
  private readonly _right = new THREE.Vector3();
  private readonly _basisMat = new THREE.Matrix4();
  private readonly _invBasis = new THREE.Matrix4();
  private readonly _camLocal = new THREE.Vector3();
  private readonly _scale = new THREE.Vector3();
  private readonly _mat4 = new THREE.Matrix4();
  private readonly _zAxis = new THREE.Vector3(0, 0, 1);
  private readonly _tmpN = new THREE.Vector3();

  private applyStormAnchor(dir: Vec3): void {
    this.stormDir.x = dir.x;
    this.stormDir.y = dir.y;
    this.stormDir.z = dir.z;

    const ref: Vec3 =
      Math.abs(dir.y) < 0.9 ? { x: 0, y: 1, z: 0 } : { x: 1, y: 0, z: 0 };
    const stormRight = normalizeVec3(crossVec3(ref, dir));
    const stormFwd = normalizeVec3(crossVec3(dir, stormRight));

    this._up.set(dir.x, dir.y, dir.z).normalize();
    this._right.set(stormRight.x, stormRight.y, stormRight.z).normalize();
    this._fwd.set(stormFwd.x, stormFwd.y, stormFwd.z).normalize();
    this._negFwd.copy(this._fwd).negate();

    this._anchorGroup.position.copy(this._up).multiplyScalar(PLANET_BASE_RADIUS);
    this._basisMat.makeBasis(this._right, this._up, this._negFwd);
    this._anchorGroup.quaternion.setFromRotationMatrix(this._basisMat);
    this._anchorGroup.updateMatrixWorld();
    this._invBasis.copy(this._anchorGroup.matrixWorld).invert();
  }

  constructor() {
    const rand = this.rng;
    this.applyStormAnchor(STORM_ZONE_DIR);

    this.streakGeo = new THREE.PlaneGeometry(1, 1);

    const offsets = new Float32Array(RAIN_DROP_COUNT * 3);
    const params = new Float32Array(RAIN_DROP_COUNT * 3);
    for (let i = 0; i < RAIN_DROP_COUNT; i++) {
      offsets[i * 3 + 0] = rand();
      offsets[i * 3 + 1] = rand();
      offsets[i * 3 + 2] = rand();
      params[i * 3 + 0] = 0.85 + rand() * 0.45;   // fall speed multiplier
      params[i * 3 + 1] = 8.4 + rand() * 6.2;     // streak base length
      params[i * 3 + 2] = 0.068 + rand() * 0.045; // thin semi-transparent needle width
    }

    this.streakMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      uniforms: {
        uTime: { value: 0 },
        uIntensity: { value: 0 },
        uScaleMultiplier: { value: 1.0 },
        uLightFactor: { value: 1.0 },
        uLocalCamPos: { value: new THREE.Vector3(0, 20, -30) },
        uBoxWidth: { value: STORM_ZONE_WIDTH },
        uBoxHeight: { value: this.currentCeilingHeight },
      },
      vertexShader: `
        attribute vec3 aOffset;
        attribute vec3 aParam;
        uniform float uTime;
        uniform float uIntensity;
        uniform float uScaleMultiplier;
        uniform vec3 uLocalCamPos;
        uniform float uBoxWidth;
        uniform float uBoxHeight;
        varying vec2 vUv;
        varying float vAlpha;

        void main() {
          vUv = uv;
          float speed = 112.0 * aParam.x;
          float dropY = fract(aOffset.y - (uTime * speed) / uBoxHeight) * uBoxHeight;
          float dropX = (aOffset.x - 0.5) * uBoxWidth;
          float dropZ = (aOffset.z - 0.5) * uBoxWidth;

          float fadeTop = smoothstep(uBoxHeight - 10.0, uBoxHeight - 72.0, dropY);
          float fadeBot = smoothstep(-6.0, 4.0, dropY);
          float distFade = 1.0 - smoothstep(uBoxWidth * 0.25, uBoxWidth * 0.49, length(vec2(dropX, dropZ)));
          vAlpha = uIntensity * fadeTop * fadeBot * distFade;
          if (vAlpha <= 0.004) {
            gl_Position = vec4(0.0, 0.0, -2.0, 1.0);
            return;
          }

          // Orient and fall strictly radially toward the planet center (straight vertical locally across the whole 840u storm zone)
          float planetR = 564.1896;
          float radialXZSq = dropX * dropX + dropZ * dropZ;
          float groundY = sqrt(max(2500.0, planetR * planetR - radialXZSq));
          vec3 surfNormal = normalize(vec3(dropX, groundY, dropZ));
          vec3 fallDir = -surfNormal;

          float alt = dropY - 6.0;
          vec3 center = vec3(0.0, -planetR, 0.0) + surfNormal * (planetR + alt);
          vec3 toCam = normalize(uLocalCamPos - center);
          vec3 crossVec = cross(fallDir, toCam);
          float crossLen = length(crossVec);
          vec3 side = crossLen > 1e-4 ? crossVec / crossLen : vec3(1.0, 0.0, 0.0);

          float len = aParam.y * uScaleMultiplier * (0.85 + 0.35 * uIntensity);
          float wid = aParam.z * uScaleMultiplier;
          vec3 worldVertex = center + side * (position.x * wid) + fallDir * (position.y * len);

          gl_Position = projectionMatrix * modelViewMatrix * vec4(worldVertex, 1.0);
        }
      `,
      fragmentShader: `
        uniform float uLightFactor;
        varying vec2 vUv;
        varying float vAlpha;
        void main() {
          float edge = 1.0 - abs(vUv.x - 0.5) * 2.0;
          float core = smoothstep(0.0, 0.72, edge);
          float tipFade = smoothstep(0.0, 0.18, vUv.y) * smoothstep(1.0, 0.55, vUv.y);
          float a = core * tipFade * vAlpha * 0.40;
          if (a < 0.01) discard;
          gl_FragColor = vec4(vec3(0.84, 0.94, 1.0) * uLightFactor, a);
        }
      `,
    });

    this.streakMesh = new THREE.InstancedMesh(this.streakGeo, this.streakMat, RAIN_DROP_COUNT);
    this.streakMesh.frustumCulled = false;
    this.streakMesh.renderOrder = 3;

    this.streakGeo.setAttribute('aOffset', new THREE.InstancedBufferAttribute(offsets, 3));
    this.streakGeo.setAttribute('aParam', new THREE.InstancedBufferAttribute(params, 3));

    const identity = new THREE.Matrix4();
    for (let i = 0; i < RAIN_DROP_COUNT; i++) {
      this.streakMesh.setMatrixAt(i, identity);
    }
    this.streakMesh.instanceMatrix.needsUpdate = true;

    this._anchorGroup.add(this.streakMesh);
    this.group.add(this._anchorGroup);

    // Ground splash ripples strictly within the fixed storm zone on the globe
    this.splashGeo = new THREE.RingGeometry(0.24, 0.40, 14);
    this.splashMat = new THREE.MeshBasicMaterial({
      color: 0xa5f3fc,
      transparent: true,
      opacity: 0.34,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    this.splashMesh = new THREE.InstancedMesh(this.splashGeo, this.splashMat, SPLASH_COUNT);
    this.splashMesh.frustumCulled = false;
    this.splashMesh.renderOrder = 2;

    for (let i = 0; i < SPLASH_COUNT; i++) {
      this.splashes.push({
        active: false,
        age: 0,
        life: 0.38 + rand() * 0.24,
        worldPos: new THREE.Vector3(),
        worldQuat: new THREE.Quaternion(),
        baseRadius: 0.48 + rand() * 0.42,
      });
      this._scale.set(0, 0, 0);
      this._mat4.compose(this.splashes[i].worldPos, this.splashes[i].worldQuat, this._scale);
      this.splashMesh.setMatrixAt(i, this._mat4);
    }
    this.splashMesh.instanceMatrix.needsUpdate = true;
    this.group.add(this.splashMesh);
    this.group.visible = false;
  }

  public setDebugOverride(intensity: number | null): void {
    this.debugOverride = intensity === null ? null : Math.max(0, Math.min(1, intensity));
  }

  public getIntensity(): number {
    return this.currentIntensity;
  }

  public getLocalIntensity(): number {
    return this.currentLocalIntensity;
  }

  public getCeilingHeight(): number {
    return this.currentCeilingHeight;
  }

  private computeScheduledIntensity(elapsedTime: number): number {
    if (this.debugOverride !== null) return this.debugOverride;
    if (elapsedTime < 45) return 0;
    const cyclePos = (elapsedTime - 45) % 300;
    if (cyclePos >= 140) return 0;
    if (cyclePos < 8) {
      const t = cyclePos / 8;
      return t * t * (3 - 2 * t);
    }
    if (cyclePos > 130) {
      const t = (140 - cyclePos) / 10;
      return t * t * (3 - 2 * t);
    }
    return 1;
  }

  private spawnZoneSplash(
    splash: StationarySplash,
    maxBallRadius: number,
    stormRadius: number,
  ): void {
    const ang = this.rng() * Math.PI * 2;
    const dist = Math.sqrt(this.rng()) * stormRadius;
    const invR = 1 / PLANET_BASE_RADIUS;

    const dx = Math.cos(ang) * dist;
    const dz = Math.sin(ang) * dist;
    const sDir = normalizeVec3({
      x: this.stormDir.x + (this._right.x * dx + this._fwd.x * dz) * invR,
      y: this.stormDir.y + (this._right.y * dx + this._fwd.y * dz) * invR,
      z: this.stormDir.z + (this._right.z * dx + this._fwd.z * dz) * invR,
    });

    const gr = terrainRadiusAt(sDir.x, sDir.y, sDir.z);
    const sn = terrainNormalAt(sDir.x, sDir.y, sDir.z);
    this._tmpN.set(sn.x, sn.y, sn.z);

    splash.active = true;
    splash.age = 0;
    splash.life = 0.36 + this.rng() * 0.22;
    splash.baseRadius = (0.48 + this.rng() * 0.42) * Math.max(1.0, Math.sqrt(maxBallRadius * 0.5));
    splash.worldPos.set(sDir.x * gr, sDir.y * gr, sDir.z * gr).addScaledVector(this._tmpN, 0.05);
    splash.worldQuat.setFromUnitVectors(this._zAxis, this._tmpN);
  }

  public update(
    elapsedTime: number,
    dt: number,
    playerDir: Vec3,
    cameraWorldPos: THREE.Vector3,
    maxBallRadius = 1.0,
    sunDir?: Vec3,
  ): RainUpdateResult {
    // Relocate the storm cell to a different grass-biome area every 60 seconds
    const minuteSlot = Math.floor(Math.max(0, elapsedTime) / 60);
    if (minuteSlot !== this.currentMinuteSlot) {
      this.currentMinuteSlot = minuteSlot;
      this.applyStormAnchor(getStormDirForMinute(minuteSlot));
      for (let i = 0; i < SPLASH_COUNT; i++) {
        this.splashes[i].active = false;
      }
    }

    this.currentCeilingHeight = computeRainCeilingHeight(maxBallRadius);
    this.currentIntensity = this.computeScheduledIntensity(elapsedTime);

    const cosAng = Math.max(-1, Math.min(1, dotVec3(playerDir, this.stormDir)));
    const distToStorm = Math.acos(cosAng) * PLANET_BASE_RADIUS;
    const stormRadius = STORM_ZONE_WIDTH * 0.46;
    const edgeStart = stormRadius * 0.65;
    const tZone = Math.max(0, Math.min(1, (distToStorm - edgeStart) / Math.max(1, stormRadius - edgeStart)));
    const zoneFactor = 1 - tZone * tZone * (3 - 2 * tZone);
    this.currentLocalIntensity = this.currentIntensity * zoneFactor;

    if (this.currentIntensity <= 0.005) {
      this.group.visible = false;
      return {
        globalIntensity: 0,
        localIntensity: 0,
        ceilingHeight: this.currentCeilingHeight,
      };
    }

    const camDist = cameraWorldPos.length();
    const camDotStorm =
      (cameraWorldPos.x * this.stormDir.x +
        cameraWorldPos.y * this.stormDir.y +
        cameraWorldPos.z * this.stormDir.z) /
      Math.max(1, camDist);
    const horizonCos = PLANET_BASE_RADIUS / Math.max(PLANET_BASE_RADIUS + 5, camDist);
    const isStormVisible =
      this.currentLocalIntensity > 0.01 || camDotStorm > horizonCos - 0.72;

    if (!isStormVisible) {
      this.group.visible = false;
      return {
        globalIntensity: this.currentIntensity,
        localIntensity: this.currentLocalIntensity,
        ceilingHeight: this.currentCeilingHeight,
      };
    }
    this.group.visible = true;

    this._anchorGroup.updateMatrixWorld();
    this._invBasis.copy(this._anchorGroup.matrixWorld).invert();
    this._camLocal.copy(cameraWorldPos).applyMatrix4(this._invBasis);

    const streakScale = Math.max(1.0, Math.sqrt(Math.max(1, maxBallRadius) * 0.5));
    const stormSunDot = sunDir ? dotVec3(this.stormDir, sunDir) : 0.4;
    const sunT = Math.max(0, Math.min(1, (stormSunDot + 0.22) / 0.52));
    const stormDay = sunT * sunT * (3 - 2 * sunT);
    const rainLightFactor = 0.24 + stormDay * 0.76;

    this.streakMat.uniforms.uTime.value = elapsedTime;
    this.streakMat.uniforms.uIntensity.value = this.currentIntensity;
    this.streakMat.uniforms.uScaleMultiplier.value = streakScale;
    this.streakMat.uniforms.uLightFactor.value = rainLightFactor;
    this.streakMat.uniforms.uBoxWidth.value = STORM_ZONE_WIDTH;
    this.streakMat.uniforms.uBoxHeight.value = this.currentCeilingHeight;
    this.streakMat.uniforms.uLocalCamPos.value.copy(this._camLocal);

    const activeDrops = Math.min(
      RAIN_DROP_COUNT,
      Math.max(1000, Math.ceil(RAIN_DROP_COUNT * (0.25 + 0.75 * this.currentIntensity))),
    );
    this.streakMesh.count = activeDrops;

    const showSplashes =
      this.currentLocalIntensity > 0.01 || camDotStorm > horizonCos - 0.24;
    this.splashMesh.visible = showSplashes;
    if (showSplashes) {
      this.splashMat.color.setRGB(
        0.65 * rainLightFactor,
        0.95 * rainLightFactor,
        0.99 * rainLightFactor,
      );
      this.splashMat.opacity = 0.30 * this.currentIntensity * (0.45 + stormDay * 0.55);
      const splashRadius = STORM_ZONE_WIDTH * 0.44;

      for (let i = 0; i < SPLASH_COUNT; i++) {
        const sp = this.splashes[i];
        if (!sp.active) {
          this.spawnZoneSplash(sp, maxBallRadius, splashRadius);
        } else {
          sp.age += dt;
          if (sp.age >= sp.life) {
            this.spawnZoneSplash(sp, maxBallRadius, splashRadius);
          }
        }

        const t = Math.min(1.0, sp.age / sp.life);
        const ringScale = sp.baseRadius * (0.35 + t * 1.55);
        this._scale.set(ringScale, ringScale, ringScale);
        this._mat4.compose(sp.worldPos, sp.worldQuat, this._scale);
        this.splashMesh.setMatrixAt(i, this._mat4);
      }
      this.splashMesh.instanceMatrix.clearUpdateRanges();
      this.splashMesh.instanceMatrix.addUpdateRange(0, SPLASH_COUNT * 16);
      this.splashMesh.instanceMatrix.needsUpdate = true;
    }

    return {
      globalIntensity: this.currentIntensity,
      localIntensity: this.currentLocalIntensity,
      ceilingHeight: this.currentCeilingHeight,
    };
  }

  public dispose(): void {
    this.streakGeo.dispose();
    this.streakMat.dispose();
    this.splashGeo.dispose();
    this.splashMat.dispose();
  }
}
