import * as THREE from 'three';
import { TRAIL_LIFETIME_SEC } from './constants';
import {
  getBiomeWeights,
  terrainNormalAt,
  terrainRadiusAt,
} from './terrainMath';

const MAX_SEGMENTS = 60;
const VERTS_PER_SEG = 6; // [L0, C0, R0, L1, C1, R1]
const INDICES_PER_SEG = 12;
const SAMPLE_SPACING = 0.6;
const MAX_DUST = 12;

interface DustParticle {
  active: boolean;
  age: number;
  life: number;
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  size: number;
}

export function computeTrailHalfWidth(ballRadius: number): number {
  return Math.min(10.0, 0.72 + Math.pow(Math.max(0, ballRadius - 1), 0.56) * 0.62);
}

/**
 * Renders a lightweight, organic ground track on grass, snow, and sand:
 * - Capped sublinear trail width & dynamic segment spacing to eliminate giant-ball overdraw lag
 * - Anti-bowtie edge clamping & surface curvature lift so turns never tear or z-fight
 * - Partial BufferAttribute uploads (only the 6-vertex ring slice written per sample)
 */
export class TrailSystem {
  public readonly group = new THREE.Group();

  private readonly ribbonGeo: THREE.BufferGeometry;
  private readonly ribbonMat: THREE.ShaderMaterial;
  private readonly ribbonMesh: THREE.Mesh;

  private readonly positions: Float32Array;
  private readonly bornTimes: Float32Array;
  private readonly crossCoords: Float32Array;
  private readonly alongCoords: Float32Array;
  private readonly tipFades: Float32Array;
  private readonly biomeAttr: Float32Array;

  private readonly posAttr: THREE.BufferAttribute;
  private readonly bornAttr: THREE.BufferAttribute;
  private readonly crossAttr: THREE.BufferAttribute;
  private readonly alongAttr: THREE.BufferAttribute;
  private readonly tipAttr: THREE.BufferAttribute;
  private readonly biomeBufferAttr: THREE.BufferAttribute;

  private writeSegmentIdx = 0;
  private strokeSegCount = 0;
  private hasPrevSample = false;
  private prevDir = new THREE.Vector3();
  private prevL = new THREE.Vector3();
  private prevC = new THREE.Vector3();
  private prevR = new THREE.Vector3();
  private prevTime = 0;
  private prevTipFade = 0;
  private prevBiome: [number, number, number] = [1, 0, 0];
  private totalArc = 0;

  private readonly dustMesh: THREE.InstancedMesh;
  private readonly dustGeo: THREE.IcosahedronGeometry;
  private readonly dustMat: THREE.MeshStandardMaterial;
  private readonly dustPool: DustParticle[] = [];
  private dustCursor = 0;
  private dustSpawnAcc = 0;

  private readonly _side = new THREE.Vector3();
  private readonly _normal = new THREE.Vector3();
  private readonly _surfNormal = new THREE.Vector3();
  private readonly _fwd = new THREE.Vector3();
  private readonly _dirTemp = new THREE.Vector3();
  private readonly _currL = new THREE.Vector3();
  private readonly _currC = new THREE.Vector3();
  private readonly _currR = new THREE.Vector3();
  private readonly _edgeDelta = new THREE.Vector3();
  private readonly _mat4 = new THREE.Matrix4();
  private readonly _quat = new THREE.Quaternion();
  private readonly _scale = new THREE.Vector3();
  private readonly _color = new THREE.Color();

  constructor(fogColor: THREE.Color, fogDensity: number) {
    const totalVerts = MAX_SEGMENTS * VERTS_PER_SEG;
    this.positions = new Float32Array(totalVerts * 3);
    this.bornTimes = new Float32Array(totalVerts);
    this.bornTimes.fill(-999);
    this.crossCoords = new Float32Array(totalVerts);
    this.alongCoords = new Float32Array(totalVerts);
    this.tipFades = new Float32Array(totalVerts);
    this.biomeAttr = new Float32Array(totalVerts * 3);

    const indices = new Uint16Array(MAX_SEGMENTS * INDICES_PER_SEG);
    for (let s = 0; s < MAX_SEGMENTS; s++) {
      const vBase = s * VERTS_PER_SEG;
      const iBase = s * INDICES_PER_SEG;
      indices[iBase + 0] = vBase + 0;
      indices[iBase + 1] = vBase + 1;
      indices[iBase + 2] = vBase + 3;

      indices[iBase + 3] = vBase + 1;
      indices[iBase + 4] = vBase + 4;
      indices[iBase + 5] = vBase + 3;

      indices[iBase + 6] = vBase + 1;
      indices[iBase + 7] = vBase + 2;
      indices[iBase + 8] = vBase + 4;

      indices[iBase + 9] = vBase + 2;
      indices[iBase + 10] = vBase + 5;
      indices[iBase + 11] = vBase + 4;
    }

    this.posAttr = new THREE.BufferAttribute(this.positions, 3);
    this.bornAttr = new THREE.BufferAttribute(this.bornTimes, 1);
    this.crossAttr = new THREE.BufferAttribute(this.crossCoords, 1);
    this.alongAttr = new THREE.BufferAttribute(this.alongCoords, 1);
    this.tipAttr = new THREE.BufferAttribute(this.tipFades, 1);
    this.biomeBufferAttr = new THREE.BufferAttribute(this.biomeAttr, 3);

    this.posAttr.setUsage(THREE.DynamicDrawUsage);
    this.bornAttr.setUsage(THREE.DynamicDrawUsage);
    this.crossAttr.setUsage(THREE.DynamicDrawUsage);
    this.alongAttr.setUsage(THREE.DynamicDrawUsage);
    this.tipAttr.setUsage(THREE.DynamicDrawUsage);
    this.biomeBufferAttr.setUsage(THREE.DynamicDrawUsage);

    this.ribbonGeo = new THREE.BufferGeometry();
    this.ribbonGeo.setAttribute('position', this.posAttr);
    this.ribbonGeo.setAttribute('aBornTime', this.bornAttr);
    this.ribbonGeo.setAttribute('aCross', this.crossAttr);
    this.ribbonGeo.setAttribute('aAlong', this.alongAttr);
    this.ribbonGeo.setAttribute('aTipFade', this.tipAttr);
    this.ribbonGeo.setAttribute('aBiome', this.biomeBufferAttr);
    this.ribbonGeo.setIndex(new THREE.BufferAttribute(indices, 1));

    this.ribbonMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -3,
      polygonOffsetUnits: -3,
      side: THREE.FrontSide,
      uniforms: {
        uTime: { value: 0 },
        uLifetime: { value: TRAIL_LIFETIME_SEC },
        uFogColor: { value: fogColor.clone() },
        uFogDensity: { value: fogDensity },
        uSunDir: { value: new THREE.Vector3(0.76, -0.24, 0.6).normalize() },
        uSunIntensity: { value: 3.5 },
        uHemiIntensity: { value: 0.28 },
      },
      vertexShader: `
        attribute float aBornTime;
        attribute float aCross;
        attribute float aAlong;
        attribute float aTipFade;
        attribute vec3 aBiome;
        uniform float uTime;
        uniform float uLifetime;
        varying float vFade;
        varying float vCross;
        varying float vAlong;
        varying float vTipFade;
        varying float vViewDepth;
        varying vec3 vBiome;
        varying vec3 vWorldPos;

        void main() {
          float age = uTime - aBornTime;
          vFade = clamp(1.0 - age / uLifetime, 0.0, 1.0);
          vCross = aCross;
          vAlong = aAlong;
          vTipFade = aTipFade;
          vBiome = aBiome;
          vec4 worldPos = modelMatrix * vec4(position, 1.0);
          vWorldPos = worldPos.xyz;
          vec4 mvPos = viewMatrix * worldPos;
          vViewDepth = -mvPos.z;
          gl_Position = projectionMatrix * mvPos;
        }
      `,
      fragmentShader: `
        uniform vec3 uFogColor;
        uniform float uFogDensity;
        uniform vec3 uSunDir;
        uniform float uSunIntensity;
        uniform float uHemiIntensity;
        varying float vFade;
        varying float vCross;
        varying float vAlong;
        varying float vTipFade;
        varying float vViewDepth;
        varying vec3 vBiome;
        varying vec3 vWorldPos;

        float trHash(vec2 p) {
          p = fract(p * vec2(127.1, 311.7));
          p += dot(p, p + 19.19);
          return fract(p.x * p.y);
        }

        float trNoise(vec2 p) {
          vec2 i = floor(p);
          vec2 f = fract(p);
          vec2 u = f * f * (3.0 - 2.0 * f);
          return mix(
            mix(trHash(i), trHash(i + vec2(1.0, 0.0)), u.x),
            mix(trHash(i + vec2(0.0, 1.0)), trHash(i + vec2(1.0, 1.0)), u.x),
            u.y
          );
        }

        void main() {
          if (vFade <= 0.008 || vTipFade <= 0.008) discard;

          float edgeNoise = (trNoise(vec2(vAlong * 2.4, vCross * 2.2)) - 0.5) * 0.22;
          float d = abs(vCross + edgeNoise * 0.42) + max(0.0, edgeNoise) * 0.30;

          float bell = pow(clamp(1.0 - d, 0.0, 1.0), 1.3);
          if (bell <= 0.015) discard;

          float fineGrain = 0.84 + 0.28 * trNoise(vec2(vAlong * 8.5, vCross * 10.0));

          vec3 grassTrack = mix(vec3(0.22, 0.28, 0.12), vec3(0.16, 0.13, 0.08), smoothstep(0.25, 0.85, bell));
          vec3 snowTrack = mix(vec3(0.62, 0.72, 0.82), vec3(0.42, 0.54, 0.68), smoothstep(0.25, 0.85, bell));
          vec3 desertTrack = mix(vec3(0.60, 0.41, 0.22), vec3(0.42, 0.28, 0.14), smoothstep(0.25, 0.85, bell));

          float bSum = max(0.001, vBiome.x + vBiome.y + vBiome.z);
          vec3 col = (grassTrack * vBiome.x + snowTrack * vBiome.y + desertTrack * vBiome.z) / bSum;
          col *= fineGrain;

          // Match planetary sunlight & night hemisphere shading so tracks never glow in darkness
          vec3 surfN = normalize(vWorldPos);
          float nDotL = max(0.0, dot(surfN, normalize(uSunDir)));
          float sunTerm = (uSunIntensity / 3.5) * nDotL;
          float hemiTerm = mix(0.28, 0.52, surfN.y * 0.5 + 0.5) * (uHemiIntensity / 0.28);
          float nightFloor = 0.06 + hemiTerm * 0.18;
          float lightScale = clamp(nightFloor + sunTerm * 0.94, 0.06, 1.04);
          col *= lightScale;

          float fadeCurve = smoothstep(0.0, 0.22, vFade) * vFade;
          float alpha = clamp(bell * 0.58 * fadeCurve * smoothstep(0.0, 1.0, vTipFade), 0.0, 0.68);

          float fogFactor = 1.0 - exp(-uFogDensity * uFogDensity * vViewDepth * vViewDepth);
          col = mix(col, uFogColor, clamp(fogFactor, 0.0, 1.0));

          gl_FragColor = vec4(col, alpha);
        }
      `,
    });

    this.ribbonMesh = new THREE.Mesh(this.ribbonGeo, this.ribbonMat);
    this.ribbonMesh.frustumCulled = false;
    this.ribbonMesh.renderOrder = 2;
    this.group.add(this.ribbonMesh);

    this.dustGeo = new THREE.IcosahedronGeometry(0.12, 0);
    this.dustMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.94,
      metalness: 0.0,
      envMapIntensity: 0.08,
    });
    this.dustMesh = new THREE.InstancedMesh(this.dustGeo, this.dustMat, MAX_DUST);
    this.dustMesh.frustumCulled = false;
    for (let i = 0; i < MAX_DUST; i++) {
      this.dustPool.push({
        active: false,
        age: 0,
        life: 0.55,
        pos: new THREE.Vector3(),
        vel: new THREE.Vector3(),
        size: 1,
      });
      this._scale.set(0, 0, 0);
      this._mat4.compose(this._dirTemp.set(0, 0, 0), this._quat.identity(), this._scale);
      this.dustMesh.setMatrixAt(i, this._mat4);
      this._color.setHex(0x6b563b);
      this.dustMesh.setColorAt(i, this._color);
    }
    this.dustMesh.instanceMatrix.needsUpdate = true;
    if (this.dustMesh.instanceColor) this.dustMesh.instanceColor.needsUpdate = true;
    this.group.add(this.dustMesh);
  }

  private sampleCrossSection(
    ballDirX: number,
    ballDirY: number,
    ballDirZ: number,
    angSpan: number,
    centerR: number,
    edgeLift: number,
    outL: THREE.Vector3,
    outC: THREE.Vector3,
    outR: THREE.Vector3,
  ): void {
    const sn = terrainNormalAt(ballDirX, ballDirY, ballDirZ);
    this._surfNormal.set(sn.x, sn.y, sn.z);

    outC.set(
      ballDirX * centerR + this._surfNormal.x * 0.08,
      ballDirY * centerR + this._surfNormal.y * 0.08,
      ballDirZ * centerR + this._surfNormal.z * 0.08,
    );

    const lx = ballDirX - this._side.x * angSpan;
    const ly = ballDirY - this._side.y * angSpan;
    const lz = ballDirZ - this._side.z * angSpan;
    const invL = 1 / (Math.hypot(lx, ly, lz) || 1);
    const nlx = lx * invL;
    const nly = ly * invL;
    const nlz = lz * invL;
    const rL = Math.max(terrainRadiusAt(nlx, nly, nlz), centerR - edgeLift * 2.5);
    outL.set(
      nlx * rL + this._surfNormal.x * edgeLift,
      nly * rL + this._surfNormal.y * edgeLift,
      nlz * rL + this._surfNormal.z * edgeLift,
    );

    const rx = ballDirX + this._side.x * angSpan;
    const ry = ballDirY + this._side.y * angSpan;
    const rz = ballDirZ + this._side.z * angSpan;
    const invR = 1 / (Math.hypot(rx, ry, rz) || 1);
    const nrx = rx * invR;
    const nry = ry * invR;
    const nrz = rz * invR;
    const rR = Math.max(terrainRadiusAt(nrx, nry, nrz), centerR - edgeLift * 2.5);
    outR.set(
      nrx * rR + this._surfNormal.x * edgeLift,
      nry * rR + this._surfNormal.y * edgeLift,
      nrz * rR + this._surfNormal.z * edgeLift,
    );
  }

  private writeVertex(
    vIdx: number,
    p: THREE.Vector3,
    bornTime: number,
    cross: number,
    along: number,
    tipFade: number,
    biome: [number, number, number],
  ): void {
    this.positions[vIdx * 3 + 0] = p.x;
    this.positions[vIdx * 3 + 1] = p.y;
    this.positions[vIdx * 3 + 2] = p.z;
    this.bornTimes[vIdx] = bornTime;
    this.crossCoords[vIdx] = cross;
    this.alongCoords[vIdx] = along;
    this.tipFades[vIdx] = tipFade;
    this.biomeAttr[vIdx * 3 + 0] = biome[0];
    this.biomeAttr[vIdx * 3 + 1] = biome[1];
    this.biomeAttr[vIdx * 3 + 2] = biome[2];
  }

  private markSegmentDirty(vBase: number): void {
    const markAttr = (attr: THREE.BufferAttribute, stride: number) => {
      attr.clearUpdateRanges();
      attr.addUpdateRange(vBase * stride, VERTS_PER_SEG * stride);
      attr.needsUpdate = true;
    };
    markAttr(this.posAttr, 3);
    markAttr(this.bornAttr, 1);
    markAttr(this.crossAttr, 1);
    markAttr(this.alongAttr, 1);
    markAttr(this.tipAttr, 1);
    markAttr(this.biomeBufferAttr, 3);
  }

  public setLighting(sunDir: THREE.Vector3, sunIntensity: number, hemiIntensity: number): void {
    this.ribbonMat.uniforms.uSunDir.value.copy(sunDir).normalize();
    this.ribbonMat.uniforms.uSunIntensity.value = sunIntensity;
    this.ribbonMat.uniforms.uHemiIntensity.value = hemiIntensity;
  }

  public reset(): void {
    this.hasPrevSample = false;
    this.strokeSegCount = 0;
    this.writeSegmentIdx = 0;
    this.bornTimes.fill(-999);
    this.bornAttr.clearUpdateRanges();
    this.bornAttr.needsUpdate = true;
    for (let i = 0; i < MAX_DUST; i++) {
      this.dustPool[i].active = false;
      this._scale.set(0, 0, 0);
      this._mat4.compose(this._dirTemp.set(0, 0, 0), this._quat.identity(), this._scale);
      this.dustMesh.setMatrixAt(i, this._mat4);
    }
    this.dustMesh.instanceMatrix.needsUpdate = true;
  }

  public update(
    elapsedTime: number,
    dt: number,
    ballDir: { x: number; y: number; z: number },
    velTan: { x: number; y: number; z: number },
    grounded: boolean,
    ballRadius: number,
  ): void {
    this.ribbonMat.uniforms.uTime.value = elapsedTime;

    const speed = Math.hypot(velTan.x, velTan.y, velTan.z);
    if (!grounded) {
      this.hasPrevSample = false;
      this.strokeSegCount = 0;
    } else if (speed > 0.35) {
      const centerR = terrainRadiusAt(ballDir.x, ballDir.y, ballDir.z);
      const trailHalfWidth = computeTrailHalfWidth(ballRadius);
      const dynamicSpacing = Math.max(SAMPLE_SPACING, trailHalfWidth * 0.55);
      this._dirTemp.set(ballDir.x, ballDir.y, ballDir.z);

      const needNewSegment =
        !this.hasPrevSample || this._dirTemp.angleTo(this.prevDir) * centerR >= dynamicSpacing;

      if (needNewSegment) {
        const elev = centerR - 564;
        const bw = getBiomeWeights(ballDir.x, ballDir.y, ballDir.z, elev);
        const curBiome: [number, number, number] = [bw.grass, bw.snow, bw.desert];

        this._fwd.set(velTan.x / speed, velTan.y / speed, velTan.z / speed);
        this._normal.set(ballDir.x, ballDir.y, ballDir.z);
        this._side.crossVectors(this._fwd, this._normal).normalize();

        const angSpan = trailHalfWidth / centerR;
        const edgeLift = 0.09 + Math.min(0.42, trailHalfWidth * 0.028);

        if (!this.hasPrevSample) {
          this.sampleCrossSection(
            ballDir.x,
            ballDir.y,
            ballDir.z,
            angSpan,
            centerR,
            edgeLift,
            this.prevL,
            this.prevC,
            this.prevR,
          );
          this.prevDir.copy(this._dirTemp);
          this.prevTime = elapsedTime;
          this.prevTipFade = 0.0;
          this.prevBiome = curBiome;
          this.strokeSegCount = 0;
          this.hasPrevSample = true;
        } else {
          const arcStep = this._dirTemp.angleTo(this.prevDir) * centerR;
          this.sampleCrossSection(
            ballDir.x,
            ballDir.y,
            ballDir.z,
            angSpan,
            centerR,
            edgeLift,
            this._currL,
            this._currC,
            this._currR,
          );

          // Anti-bowtie guard: prevent inner edge from folding backward past previous edge on sharp turns
          this._edgeDelta.subVectors(this._currL, this.prevL);
          if (this._edgeDelta.dot(this._fwd) < 0) {
            this._currL.copy(this.prevL).addScaledVector(this._fwd, 0.05);
          }
          this._edgeDelta.subVectors(this._currR, this.prevR);
          if (this._edgeDelta.dot(this._fwd) < 0) {
            this._currR.copy(this.prevR).addScaledVector(this._fwd, 0.05);
          }

          this.strokeSegCount++;
          const currTipFade = Math.min(1.0, this.strokeSegCount / 3.0);
          const nextArc = this.totalArc + arcStep;
          const vBase = this.writeSegmentIdx * VERTS_PER_SEG;

          this.writeVertex(
            vBase + 0,
            this.prevL,
            this.prevTime,
            -1,
            this.totalArc,
            this.prevTipFade,
            this.prevBiome,
          );
          this.writeVertex(
            vBase + 1,
            this.prevC,
            this.prevTime,
            0,
            this.totalArc,
            this.prevTipFade,
            this.prevBiome,
          );
          this.writeVertex(
            vBase + 2,
            this.prevR,
            this.prevTime,
            1,
            this.totalArc,
            this.prevTipFade,
            this.prevBiome,
          );
          this.writeVertex(
            vBase + 3,
            this._currL,
            elapsedTime,
            -1,
            nextArc,
            currTipFade,
            curBiome,
          );
          this.writeVertex(
            vBase + 4,
            this._currC,
            elapsedTime,
            0,
            nextArc,
            currTipFade,
            curBiome,
          );
          this.writeVertex(
            vBase + 5,
            this._currR,
            elapsedTime,
            1,
            nextArc,
            currTipFade,
            curBiome,
          );

          this.markSegmentDirty(vBase);

          this.writeSegmentIdx = (this.writeSegmentIdx + 1) % MAX_SEGMENTS;
          this.prevDir.copy(this._dirTemp);
          this.prevL.copy(this._currL);
          this.prevC.copy(this._currC);
          this.prevR.copy(this._currR);
          this.prevTime = elapsedTime;
          this.prevTipFade = currTipFade;
          this.prevBiome = curBiome;
          this.totalArc = nextArc;
        }
      }

      if (speed > 3.5) {
        this.dustSpawnAcc += dt * Math.min(20, speed * 1.0);
        let colorDirty = false;
        while (this.dustSpawnAcc >= 1) {
          this.dustSpawnAcc -= 1;
          const idx = this.dustCursor;
          const p = this.dustPool[idx];
          this.dustCursor = (this.dustCursor + 1) % MAX_DUST;
          p.active = true;
          p.age = 0;
          p.life = 0.45 + Math.random() * 0.25;
          p.size = (0.55 + Math.random() * 0.55) * Math.min(1.8, 0.5 + Math.sqrt(ballRadius) * 0.28);

          const elev = centerR - 564;
          const bw = getBiomeWeights(ballDir.x, ballDir.y, ballDir.z, elev);

          this._normal.set(ballDir.x, ballDir.y, ballDir.z);
          this._fwd.set(velTan.x / speed, velTan.y / speed, velTan.z / speed);
          this._side.crossVectors(this._fwd, this._normal).normalize();

          const trailHalfWidth = computeTrailHalfWidth(ballRadius);
          const sideJitter = (Math.random() - 0.5) * Math.min(trailHalfWidth * 1.4, ballRadius * 0.9);
          p.pos
            .copy(this._normal)
            .multiplyScalar(centerR + 0.14)
            .addScaledVector(this._fwd, -Math.min(8.0, ballRadius * 0.65))
            .addScaledVector(this._side, sideJitter);
          p.vel
            .copy(this._normal)
            .multiplyScalar(1.3 + Math.random() * 1.5)
            .addScaledVector(this._fwd, -speed * 0.16)
            .addScaledVector(this._side, sideJitter * 1.2);

          const rCol = 0.30 * bw.grass + 0.66 * bw.snow + 0.68 * bw.desert;
          const gCol = 0.38 * bw.grass + 0.72 * bw.snow + 0.52 * bw.desert;
          const bCol = 0.18 * bw.grass + 0.78 * bw.snow + 0.32 * bw.desert;
          this._color.setRGB(rCol, gCol, bCol);
          this.dustMesh.setColorAt(idx, this._color);
          colorDirty = true;
        }
        if (colorDirty && this.dustMesh.instanceColor) {
          this.dustMesh.instanceColor.needsUpdate = true;
        }
      }
    }

    let dustDirty = false;
    for (let i = 0; i < MAX_DUST; i++) {
      const p = this.dustPool[i];
      if (!p.active) continue;
      dustDirty = true;
      p.age += dt;
      if (p.age >= p.life) {
        p.active = false;
        this._scale.set(0, 0, 0);
        this._mat4.compose(p.pos, this._quat.identity(), this._scale);
        this.dustMesh.setMatrixAt(i, this._mat4);
      } else {
        p.pos.addScaledVector(p.vel, dt);
        p.vel.multiplyScalar(Math.exp(-3.5 * dt));
        const t = 1 - p.age / p.life;
        const s = p.size * Math.sin(t * Math.PI * 0.5);
        this._scale.setScalar(s);
        this._mat4.compose(p.pos, this._quat.identity(), this._scale);
        this.dustMesh.setMatrixAt(i, this._mat4);
      }
    }
    if (dustDirty) {
      this.dustMesh.instanceMatrix.needsUpdate = true;
    }
  }

  public dispose(): void {
    this.ribbonGeo.dispose();
    this.ribbonMat.dispose();
    this.dustGeo.dispose();
    this.dustMat.dispose();
  }
}
