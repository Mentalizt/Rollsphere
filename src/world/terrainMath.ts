import {
  ABSORB_MIN_SIZE_RATIO,
  BALL_COLLISION_BIG_LOSS_DIAM,
  BALL_COLLISION_CHIP_COOLDOWN_SEC,
  BALL_COLLISION_SMALL_LOSS_DIAM,
  BALL_RADIUS_GROWTH_PER_ORB,
  BALL_RADIUS_UNITS,
  GROWTH_TIER_DIAMETER_STEP,
  MAX_HILL_HEIGHT,
  METEOR_PLAYER_SAFE_MARGIN,
  METEOR_SKY_ALTITUDE_MULTIPLIER,
  PLANET_BASE_RADIUS,
  ROCK_SMASH_HEIGHT_RATIO,
  SKY_PRIMARY_RADIUS,
  SPEED_BOOST_PER_ORB,
  TARGET_FRAME_INTERVAL_MS,
  TREE_SMASH_HEIGHT_RATIO,
} from './constants.ts';

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface BiomeWeights {
  grass: number;
  snow: number;
  desert: number;
}

export type ObstacleKind = 'tree' | 'rock' | 'plant';

export interface RockColliderTransform {
  /** World-space origin at the base (0,0,0) of the rock mesh */
  basePos: Vec3;
  /** World-space unit +X axis of the rock */
  axisX: Vec3;
  /** World-space unit +Y axis of the rock (aligned with radial obs.dir) */
  axisY: Vec3;
  /** World-space unit +Z axis of the rock */
  axisZ: Vec3;
  /** Non-uniform instance scale (sx, sy, sz) */
  scale: Vec3;
  /** Shared normalized rock triangles (9 floats per triangle: ax,ay,az,bx,by,bz,cx,cy,cz) */
  triangles: Float32Array;
}

export interface ObstacleCollider {
  id: number;
  kind: ObstacleKind;
  /** Unit sphere direction from planet center */
  dir: Vec3;
  /** Base ground radius at obstacle center */
  groundR: number;
  /** Horizontal broadphase / trunk collision radius in world units */
  radius: number;
  /** Height above ground in world units (0.5..4 for plants, 5..50 for trees/rocks) */
  height: number;
  /** True for biome plants that are always smashable at any ball size */
  alwaysSmashable?: boolean;
  /** Exact oriented polyhedral mesh transform for zero-margin rock collision */
  rockTransform?: RockColliderTransform;
  /** Set true once smashed */
  destroyed?: boolean;
}

export interface BallSimState {
  /** Unit normal direction from planet center to ball */
  dir: Vec3;
  /** Radial distance from planet center to ball center */
  radius: number;
  /** Current physical & visual ball radius in world units (starts at 1.0 = 2 birim tall) */
  ballRadius: number;
  /** Radial velocity (positive = outward) */
  radialVel: number;
  /** Tangential velocity vector perpendicular to dir (in world units/sec) */
  velTan: Vec3;
  /** Whether ball is touching the terrain */
  grounded: boolean;
  /** Forward direction in tangent plane (parallel-transported) */
  forwardTan: Vec3;
}

export interface CompetingBall {
  id: number;
  alive: boolean;
  dir: Vec3;
  radius: number;
  ballRadius: number;
  velTan: Vec3;
  collectedOrbs: number;
}

export interface JoystickOutput {
  x: number;
  y: number;
  knobOffsetX: number;
  knobOffsetY: number;
}

export function normalizeVec3(v: Vec3): Vec3 {
  const len = Math.hypot(v.x, v.y, v.z);
  if (len < 1e-10) {
    return { x: 0, y: 0, z: 1 };
  }
  return { x: v.x / len, y: v.y / len, z: v.z / len };
}

export function dotVec3(a: Vec3, b: Vec3): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

export function crossVec3(a: Vec3, b: Vec3): Vec3 {
  return {
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x,
  };
}

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / (edge1 - edge0));
  return t * t * (3 - 2 * t);
}

function hash3(ix: number, iy: number, iz: number): number {
  const n = Math.sin(ix * 127.1 + iy * 311.7 + iz * 74.7) * 43758.5453123;
  return n - Math.floor(n);
}

function valueNoise3D(x: number, y: number, z: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fy = y - iy;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const uz = fz * fz * (3 - 2 * fz);

  const c000 = hash3(ix, iy, iz);
  const c100 = hash3(ix + 1, iy, iz);
  const c010 = hash3(ix, iy + 1, iz);
  const c110 = hash3(ix + 1, iy + 1, iz);
  const c001 = hash3(ix, iy, iz + 1);
  const c101 = hash3(ix + 1, iy, iz + 1);
  const c011 = hash3(ix, iy + 1, iz + 1);
  const c111 = hash3(ix + 1, iy + 1, iz + 1);

  const x00 = c000 + (c100 - c000) * ux;
  const x10 = c010 + (c110 - c010) * ux;
  const x01 = c001 + (c101 - c001) * ux;
  const x11 = c011 + (c111 - c011) * ux;
  const y0 = x00 + (x10 - x00) * uy;
  const y1 = x01 + (x11 - x01) * uy;
  return y0 + (y1 - y0) * uz;
}

function rawHillField(nx: number, ny: number, nz: number): number {
  const spawnDip = Math.pow(Math.max(0, nz), 5.0);

  const n1 = valueNoise3D(nx * 2.6 + 1.9, ny * 2.6 + 3.4, nz * 2.6 + 0.7);
  const n2 = valueNoise3D(nx * 5.2 + 7.1, ny * 5.2 + 2.3, nz * 5.2 + 5.8);
  const n3 = valueNoise3D(nx * 9.5 + 4.4, ny * 9.5 + 8.1, nz * 9.5 + 1.2);
  const wave =
    Math.sin(nx * 3.8 + nz * 2.2) * Math.cos(ny * 3.6 - nx * 1.4) * 0.14 +
    Math.cos(nz * 4.5 - ny * 2.7) * 0.08;

  const dAhead = nx * 0.062 + ny * 0.088 + nz * 0.9942;
  const peakA = Math.exp(-Math.max(0, 1 - dAhead) * 180.0) * 0.52;
  const peakB = Math.pow(Math.max(0, nx * -0.58 + ny * 0.62 + nz * -0.52), 2.8) * 0.48;
  const peakC = Math.pow(Math.max(0, nx * 0.65 + ny * -0.55 + nz * -0.52), 2.8) * 0.44;

  const fbm = n1 * 0.58 + n2 * 0.28 + n3 * 0.12 + wave + peakA + peakB + peakC - spawnDip * 0.44;
  return clamp01((fbm - 0.15) / 0.85);
}

export function getBiomeWeights(
  nx: number,
  ny: number,
  nz: number,
  elev: number,
): BiomeWeights {
  const lat = Math.abs(ny);
  const aridityNoise =
    valueNoise3D(nx * 2.2 + 12.4, ny * 2.2 + 4.1, nz * 2.2 + 9.3) * 0.7 +
    Math.sin(nx * 2.1 - nz * 1.6) * 0.18 +
    0.15;

  // Target ~1/5 (20%) Snow: polar caps + high alpine summits + small near-spawn patch
  const polarSnow = smoothstep(0.80, 0.97, lat + (aridityNoise - 0.5) * 0.11);
  const alpineSnow = smoothstep(42.0, 48.5, elev);
  const nearSnowSpot = smoothstep(
    0.986,
    0.996,
    nx * -0.16 + ny * 0.18 + nz * 0.97,
  );
  const snowRaw = clamp01(Math.max(polarSnow, alpineSnow, nearSnowSpot));

  // Target ~1/5 (20%) Desert in temperate/equatorial belt, leaving ~3/5 (60%) Grass
  const spawnCalm = smoothstep(0.9985, 0.994, nz);
  const desertTemp = (1 - smoothstep(0.68, 0.88, lat)) * spawnCalm;
  const nearDesertSpot = smoothstep(
    0.987,
    0.996,
    nx * 0.17 + ny * 0.10 + nz * 0.98,
  );
  const globalDesert = smoothstep(0.528, 0.688, aridityNoise) * desertTemp;
  const desertRaw = clamp01(Math.max(globalDesert, nearDesertSpot) * (1 - snowRaw));

  const snow = snowRaw;
  const desert = Math.min(1 - snow, desertRaw);
  const grass = Math.max(0, 1 - snow - desert);
  return { grass, snow, desert };
}

export function terrainHeightAt(nx: number, ny: number, nz: number): number {
  const invLen = 1 / (Math.hypot(nx, ny, nz) || 1);
  const x = nx * invLen;
  const y = ny * invLen;
  const z = nz * invLen;
  const h = rawHillField(x, y, z) * MAX_HILL_HEIGHT;
  return Math.max(0, Math.min(MAX_HILL_HEIGHT, h));
}

export function terrainRadiusAt(nx: number, ny: number, nz: number): number {
  return PLANET_BASE_RADIUS + terrainHeightAt(nx, ny, nz);
}

export function terrainNormalAt(nx: number, ny: number, nz: number): Vec3 {
  const dir = normalizeVec3({ x: nx, y: ny, z: nz });
  const ref: Vec3 = Math.abs(dir.y) < 0.9 ? { x: 0, y: 1, z: 0 } : { x: 1, y: 0, z: 0 };
  const t1 = normalizeVec3(crossVec3(ref, dir));
  const t2 = normalizeVec3(crossVec3(dir, t1));

  const epsAngle = 0.0012;
  const p1p = normalizeVec3({
    x: dir.x + t1.x * epsAngle,
    y: dir.y + t1.y * epsAngle,
    z: dir.z + t1.z * epsAngle,
  });
  const p1m = normalizeVec3({
    x: dir.x - t1.x * epsAngle,
    y: dir.y - t1.y * epsAngle,
    z: dir.z - t1.z * epsAngle,
  });
  const p2p = normalizeVec3({
    x: dir.x + t2.x * epsAngle,
    y: dir.y + t2.y * epsAngle,
    z: dir.z + t2.z * epsAngle,
  });
  const p2m = normalizeVec3({
    x: dir.x - t2.x * epsAngle,
    y: dir.y - t2.y * epsAngle,
    z: dir.z - t2.z * epsAngle,
  });

  const r1p = terrainRadiusAt(p1p.x, p1p.y, p1p.z);
  const r1m = terrainRadiusAt(p1m.x, p1m.y, p1m.z);
  const r2p = terrainRadiusAt(p2p.x, p2p.y, p2p.z);
  const r2m = terrainRadiusAt(p2m.x, p2m.y, p2m.z);

  const v1: Vec3 = {
    x: p1p.x * r1p - p1m.x * r1m,
    y: p1p.y * r1p - p1m.y * r1m,
    z: p1p.z * r1p - p1m.z * r1m,
  };
  const v2: Vec3 = {
    x: p2p.x * r2p - p2m.x * r2m,
    y: p2p.y * r2p - p2m.y * r2m,
    z: p2p.z * r2p - p2m.z * r2m,
  };

  let normal = normalizeVec3(crossVec3(v1, v2));
  if (dotVec3(normal, dir) < 0) {
    normal = { x: -normal.x, y: -normal.y, z: -normal.z };
  }
  return normal;
}

export function terrainSlopeDegAt(nx: number, ny: number, nz: number): number {
  const dir = normalizeVec3({ x: nx, y: ny, z: nz });
  const normal = terrainNormalAt(dir.x, dir.y, dir.z);
  const cosTheta = Math.max(-1, Math.min(1, dotVec3(dir, normal)));
  return (Math.acos(cosTheta) * 180) / Math.PI;
}

export function parallelTransport(vec: Vec3, oldDir: Vec3, newDir: Vec3): Vec3 {
  const axis = crossVec3(oldDir, newDir);
  const sinA = Math.hypot(axis.x, axis.y, axis.z);
  if (sinA < 1e-8) {
    const d = dotVec3(vec, newDir);
    return normalizeVec3({
      x: vec.x - d * newDir.x,
      y: vec.y - d * newDir.y,
      z: vec.z - d * newDir.z,
    });
  }
  const cosA = Math.max(-1, Math.min(1, dotVec3(oldDir, newDir)));
  const k = { x: axis.x / sinA, y: axis.y / sinA, z: axis.z / sinA };
  const kCrossV = crossVec3(k, vec);
  const kDotV = dotVec3(k, vec);
  const rotated: Vec3 = {
    x: vec.x * cosA + kCrossV.x * sinA + k.x * kDotV * (1 - cosA),
    y: vec.y * cosA + kCrossV.y * sinA + k.y * kDotV * (1 - cosA),
    z: vec.z * cosA + kCrossV.z * sinA + k.z * kDotV * (1 - cosA),
  };
  const d = dotVec3(rotated, newDir);
  return normalizeVec3({
    x: rotated.x - d * newDir.x,
    y: rotated.y - d * newDir.y,
    z: rotated.z - d * newDir.z,
  });
}

const COLLIDER_GRID_SCALE = 10;
const COLLIDER_GRID_DIM = 21; // floor((-1..1 + 1.05) * 10) -> [0..20]
const COLLIDER_GRID_SIZE = COLLIDER_GRID_DIM * COLLIDER_GRID_DIM * COLLIDER_GRID_DIM;

/**
 * Dense flat 3D spatial grid over unit sphere directions for zero-allocation O(1) obstacle lookup,
 * separating solid trees/rocks from small smashable plants.
 */
export class SpatialColliderGrid {
  private readonly solidBuckets: Array<ObstacleCollider[] | undefined> = new Array(COLLIDER_GRID_SIZE);
  private readonly plantBuckets: Array<ObstacleCollider[] | undefined> = new Array(COLLIDER_GRID_SIZE);

  constructor(colliders: ObstacleCollider[]) {
    for (let i = 0; i < colliders.length; i++) {
      const c = colliders[i];
      const idx = this.cellIndex(c.dir.x, c.dir.y, c.dir.z);
      const store = c.kind === 'plant' ? this.plantBuckets : this.solidBuckets;
      let list = store[idx];
      if (!list) {
        list = [];
        store[idx] = list;
      }
      list.push(c);
    }
  }

  private quantize(v: number): number {
    const q = Math.floor((v + 1.05) * COLLIDER_GRID_SCALE);
    return q < 0 ? 0 : q >= COLLIDER_GRID_DIM ? COLLIDER_GRID_DIM - 1 : q;
  }

  private cellIndex(nx: number, ny: number, nz: number): number {
    const ix = this.quantize(nx);
    const iy = this.quantize(ny);
    const iz = this.quantize(nz);
    return (ix * COLLIDER_GRID_DIM + iy) * COLLIDER_GRID_DIM + iz;
  }

  public queryNearby(dir: Vec3, out: ObstacleCollider[], ring = 1, plantRing = ring): void {
    out.length = 0;
    const clampedRing = Math.min(4, Math.max(1, ring));
    const clampedPlantRing = plantRing < 0 ? -1 : Math.min(clampedRing, plantRing);
    const cx = this.quantize(dir.x);
    const cy = this.quantize(dir.y);
    const cz = this.quantize(dir.z);

    const xMin = Math.max(0, cx - clampedRing);
    const xMax = Math.min(COLLIDER_GRID_DIM - 1, cx + clampedRing);
    const yMin = Math.max(0, cy - clampedRing);
    const yMax = Math.min(COLLIDER_GRID_DIM - 1, cy + clampedRing);
    const zMin = Math.max(0, cz - clampedRing);
    const zMax = Math.min(COLLIDER_GRID_DIM - 1, cz + clampedRing);

    for (let ix = xMin; ix <= xMax; ix++) {
      const ixBase = ix * COLLIDER_GRID_DIM;
      const inPlantX = clampedPlantRing >= 0 && Math.abs(ix - cx) <= clampedPlantRing;
      for (let iy = yMin; iy <= yMax; iy++) {
        const ixyBase = (ixBase + iy) * COLLIDER_GRID_DIM;
        const inPlantXY = inPlantX && Math.abs(iy - cy) <= clampedPlantRing;
        for (let iz = zMin; iz <= zMax; iz++) {
          const idx = ixyBase + iz;
          const solidList = this.solidBuckets[idx];
          if (solidList) {
            for (let i = 0; i < solidList.length; i++) {
              const obs = solidList[i];
              if (!obs.destroyed) out.push(obs);
            }
          }
          if (inPlantXY && Math.abs(iz - cz) <= clampedPlantRing) {
            const plantList = this.plantBuckets[idx];
            if (plantList) {
              for (let i = 0; i < plantList.length; i++) {
                const obs = plantList[i];
                if (!obs.destroyed) out.push(obs);
              }
            }
          }
        }
      }
    }
  }
}

/**
 * Computes exact closest point on 3D triangle (A, B, C) to point P (Christer Ericson).
 * Returns [px, py, pz] into `out`.
 */
function closestPointOnTriangle(
  px: number,
  py: number,
  pz: number,
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number,
  cx: number,
  cy: number,
  cz: number,
  out: [number, number, number],
): void {
  const abx = bx - ax;
  const aby = by - ay;
  const abz = bz - az;
  const acx = cx - ax;
  const acy = cy - ay;
  const acz = cz - az;
  const apx = px - ax;
  const apy = py - ay;
  const apz = pz - az;

  const d1 = abx * apx + aby * apy + abz * apz;
  const d2 = acx * apx + acy * apy + acz * apz;
  if (d1 <= 0 && d2 <= 0) {
    out[0] = ax;
    out[1] = ay;
    out[2] = az;
    return;
  }

  const bpx = px - bx;
  const bpy = py - by;
  const bpz = pz - bz;
  const d3 = abx * bpx + aby * bpy + abz * bpz;
  const d4 = acx * bpx + acy * bpy + acz * bpz;
  if (d3 >= 0 && d4 <= d3) {
    out[0] = bx;
    out[1] = by;
    out[2] = bz;
    return;
  }

  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    const v = d1 / (d1 - d3);
    out[0] = ax + v * abx;
    out[1] = ay + v * aby;
    out[2] = az + v * abz;
    return;
  }

  const cpx = px - cx;
  const cpy = py - cy;
  const cpz = pz - cz;
  const d5 = abx * cpx + aby * cpy + abz * cpz;
  const d6 = acx * cpx + acy * cpy + acz * cpz;
  if (d6 >= 0 && d5 <= d6) {
    out[0] = cx;
    out[1] = cy;
    out[2] = cz;
    return;
  }

  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    const w = d2 / (d2 - d6);
    out[0] = ax + w * acx;
    out[1] = ay + w * acy;
    out[2] = az + w * acz;
    return;
  }

  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
    const w = (d4 - d3) / (d4 - d3 + (d5 - d6));
    out[0] = bx + w * (cx - bx);
    out[1] = by + w * (cy - by);
    out[2] = bz + w * (cz - bz);
    return;
  }

  const denom = 1 / (va + vb + vc);
  const v = vb * denom;
  const w = vc * denom;
  out[0] = ax + abx * v + acx * w;
  out[1] = ay + aby * v + acy * w;
  out[2] = az + abz * v + acz * w;
}

const _triClosest: [number, number, number] = [0, 0, 0];

/**
 * Counts crossings of a tilted ray (+rx, +ry, +rz) from (lx, ly, lz) against a scaled rock mesh.
 */
function countRayCrossingsScaledMesh(
  lx: number,
  ly: number,
  lz: number,
  rx: number,
  ry: number,
  rz: number,
  tris: Float32Array,
  sx: number,
  sy: number,
  sz: number,
): number {
  let hits = 0;
  for (let t = 0; t < tris.length; t += 9) {
    const ax = tris[t] * sx;
    const ay = tris[t + 1] * sy;
    const az = tris[t + 2] * sz;
    const e1x = tris[t + 3] * sx - ax;
    const e1y = tris[t + 4] * sy - ay;
    const e1z = tris[t + 5] * sz - az;
    const e2x = tris[t + 6] * sx - ax;
    const e2y = tris[t + 7] * sy - ay;
    const e2z = tris[t + 8] * sz - az;

    const px = ry * e2z - rz * e2y;
    const py = rz * e2x - rx * e2z;
    const pz = rx * e2y - ry * e2x;

    const det = e1x * px + e1y * py + e1z * pz;
    if (det > -1e-9 && det < 1e-9) continue;
    const invDet = 1 / det;

    const tx = lx - ax;
    const ty = ly - ay;
    const tz = lz - az;
    const u = (tx * px + ty * py + tz * pz) * invDet;
    if (u < 0 || u > 1) continue;

    const qx = ty * e1z - tz * e1y;
    const qy = tz * e1x - tx * e1z;
    const qz = tx * e1y - ty * e1x;
    const v = (rx * qx + ry * qy + rz * qz) * invDet;
    if (v < 0 || u + v > 1) continue;

    const dist = (e2x * qx + e2y * qy + e2z * qz) * invDet;
    if (dist > 1e-6) {
      hits++;
    }
  }
  return hits;
}

/**
 * True ONLY if point (lx, ly, lz) lies strictly inside a closed watertight rock polyhedron.
 * Tests two opposite tilted rays so open test walls can never false-trigger interior pushout.
 */
function isPointInsideClosedScaledMesh(
  lx: number,
  ly: number,
  lz: number,
  tris: Float32Array,
  sx: number,
  sy: number,
  sz: number,
): boolean {
  if (tris.length < 36) return false; // Closed polyhedron has at least 4 triangles
  const forwardHits = countRayCrossingsScaledMesh(
    lx,
    ly,
    lz,
    1.0,
    0.13719,
    0.07311,
    tris,
    sx,
    sy,
    sz,
  );
  if ((forwardHits & 1) === 0) return false;
  const backwardHits = countRayCrossingsScaledMesh(
    lx,
    ly,
    lz,
    -1.0,
    -0.13719,
    -0.07311,
    tris,
    sx,
    sy,
    sz,
  );
  return (backwardHits & 1) === 1;
}

export function getObstacleSmashRatio(obs: Pick<ObstacleCollider, 'kind'>): number {
  return obs.kind === 'rock' ? ROCK_SMASH_HEIGHT_RATIO : TREE_SMASH_HEIGHT_RATIO;
}

/**
 * Resolves solid sphere-vs-obstacle collisions in spherical tangent space.
 * - Trees: uses exact trunk radius (`obs.radius`).
 * - Rocks/mountains: uses zero-margin exact polyhedral mesh collision (`obs.rockTransform`)
 *   at the ball's exact world position & height, eliminating invisible air gaps.
 * - Trees smash once `ballDiameter >= obs.height * 2`, while rocks/mountains smash once
 *   `ballDiameter >= obs.height * 2.5`.
 */
export function resolveObstacleCollisions(
  dir: Vec3,
  ballCenterRadius: number,
  ballRadius: number,
  velTan: Vec3,
  nearbyColliders: ObstacleCollider[],
  outSmashedIds?: number[],
): {
  dir: Vec3;
  velTan: Vec3;
  collided: boolean;
  collidedKind: ObstacleKind | null;
  collidedImpactSpeed: number;
} {
  let curDir = dir;
  let vx = velTan.x;
  let vy = velTan.y;
  let vz = velTan.z;
  let collided = false;
  let collidedKind: ObstacleKind | null = null;
  let collidedImpactSpeed = 0;

  const ballBottom = ballCenterRadius - ballRadius;
  const ballDiameter = ballRadius * 2;
  const ballRadiusSq = ballRadius * ballRadius;

  for (let pass = 0; pass < 2; pass++) {
    for (let i = 0; i < nearbyColliders.length; i++) {
      const obs = nearbyColliders[i];
      if (obs.destroyed) continue;
      if (ballBottom > obs.groundR + obs.height) continue;

      if (obs.kind === 'rock' && obs.rockTransform) {
        const rt = obs.rockTransform;
        const bxW = curDir.x * ballCenterRadius;
        const byW = curDir.y * ballCenterRadius;
        const bzW = curDir.z * ballCenterRadius;

        const dx = bxW - rt.basePos.x;
        const dy = byW - rt.basePos.y;
        const dz = bzW - rt.basePos.z;

        // Transform ball center into rock's metric local coordinate frame
        const lx = dx * rt.axisX.x + dy * rt.axisX.y + dz * rt.axisX.z;
        const ly = dx * rt.axisY.x + dy * rt.axisY.y + dz * rt.axisY.z;
        const lz = dx * rt.axisZ.x + dy * rt.axisZ.y + dz * rt.axisZ.z;

        // Fast broadphase cull
        const horizDist = Math.hypot(lx, lz);
        if (horizDist >= obs.radius + ballRadius || ly < -ballRadius || ly > rt.scale.y + ballRadius) {
          continue;
        }

        const canSmash = ballDiameter >= obs.height * getObstacleSmashRatio(obs);
        // Fast smash path when well inside broadphase footprint
        if (canSmash && horizDist <= obs.radius * 0.78 + ballRadius) {
          obs.destroyed = true;
          if (outSmashedIds) {
            outSmashedIds.push(obs.id);
          }
          const sizeRatio = Math.min(1, obs.height / Math.max(0.1, ballDiameter));
          const slow = 1 - 0.08 * sizeRatio * sizeRatio;
          vx *= slow;
          vy *= slow;
          vz *= slow;
          continue;
        }

        const tris = rt.triangles;
        const sx = rt.scale.x;
        const sy = rt.scale.y;
        const sz = rt.scale.z;

        let bestDistSq = Infinity;
        let bestPx = 0;
        let bestPy = 0;
        let bestPz = 0;

        for (let t = 0; t < tris.length; t += 9) {
          const ax = tris[t] * sx;
          const ay = tris[t + 1] * sy;
          const az = tris[t + 2] * sz;
          const bx = tris[t + 3] * sx;
          const by = tris[t + 4] * sy;
          const bz = tris[t + 5] * sz;
          const cx = tris[t + 6] * sx;
          const cy = tris[t + 7] * sy;
          const cz = tris[t + 8] * sz;

          closestPointOnTriangle(lx, ly, lz, ax, ay, az, bx, by, bz, cx, cy, cz, _triClosest);
          const cxp = lx - _triClosest[0];
          const cyp = ly - _triClosest[1];
          const czp = lz - _triClosest[2];
          const dSq = cxp * cxp + cyp * cyp + czp * czp;
          if (dSq < bestDistSq) {
            bestDistSq = dSq;
            bestPx = _triClosest[0];
            bestPy = _triClosest[1];
            bestPz = _triClosest[2];
          }
        }

        const mayBeInside = horizDist < obs.radius && ly >= 0 && ly <= sy;
        const insideRock =
          mayBeInside && isPointInsideClosedScaledMesh(lx, ly, lz, tris, sx, sy, sz);

        if (!insideRock && bestDistSq >= ballRadiusSq) {
          continue;
        }

        // Smash rock once ball diameter >= 2x rock height (also catches flared base edges!)
        if (canSmash) {
          obs.destroyed = true;
          if (outSmashedIds) {
            outSmashedIds.push(obs.id);
          }
          const sizeRatio = Math.min(1, obs.height / Math.max(0.1, ballDiameter));
          const slow = 1 - 0.08 * sizeRatio * sizeRatio;
          vx *= slow;
          vy *= slow;
          vz *= slow;
          continue;
        }

        collided = true;
        // Outside surface contact: push along (lx - bestPx, lz - bestPz).
        // Strictly inside closed mesh: push out past nearest exit face (bestPx - lx, bestPz - lz).
        let hx = insideRock ? bestPx - lx : lx - bestPx;
        let hz = insideRock ? bestPz - lz : lz - bestPz;
        let curH = Math.hypot(hx, hz);
        if (curH < 1e-5) {
          hx = lx;
          hz = lz;
          curH = Math.hypot(hx, hz);
          if (curH < 1e-5) {
            hx = 1;
            hz = 0;
            curH = 1;
          }
        }
        hx /= curH;
        hz /= curH;

        let newLx: number;
        let newLz: number;
        if (insideRock) {
          const pushFromSurf = ballRadius + 0.005;
          if (Math.hypot(bestPx - lx, bestPz - lz) > 1e-4) {
            newLx = bestPx + hx * pushFromSurf;
            newLz = bestPz + hz * pushFromSurf;
          } else {
            const pushOut = ballRadius + Math.sqrt(bestDistSq) + 0.005;
            newLx = lx + hx * pushOut;
            newLz = lz + hz * pushOut;
          }
        } else {
          const dyContact = ly - bestPy;
          const reqH = Math.sqrt(Math.max(0.0001, ballRadiusSq - dyContact * dyContact)) + 0.004;
          const rawCurH = Math.hypot(lx - bestPx, lz - bestPz);
          if (rawCurH >= 1e-5) {
            const finalH = Math.max(rawCurH, reqH);
            newLx = bestPx + hx * finalH;
            newLz = bestPz + hz * finalH;
          } else {
            newLx = bestPx + hx * reqH;
            newLz = bestPz + hz * reqH;
          }
        }

        // Convert resolved local XZ + original ly back to world unit direction
        const targetWorld = {
          x: rt.basePos.x + rt.axisX.x * newLx + rt.axisY.x * ly + rt.axisZ.x * newLz,
          y: rt.basePos.y + rt.axisX.y * newLx + rt.axisY.y * ly + rt.axisZ.y * newLz,
          z: rt.basePos.z + rt.axisX.z * newLx + rt.axisY.z * ly + rt.axisZ.z * newLz,
        };
        curDir = normalizeVec3(targetWorld);

        const pushWorldX = rt.axisX.x * hx + rt.axisZ.x * hz;
        const pushWorldY = rt.axisX.y * hx + rt.axisZ.y * hz;
        const pushWorldZ = rt.axisX.z * hx + rt.axisZ.z * hz;
        const pwRad = pushWorldX * curDir.x + pushWorldY * curDir.y + pushWorldZ * curDir.z;
        let nx = pushWorldX - pwRad * curDir.x;
        let ny = pushWorldY - pwRad * curDir.y;
        let nz = pushWorldZ - pwRad * curDir.z;
        const nLen = Math.hypot(nx, ny, nz) || 1;
        nx /= nLen;
        ny /= nLen;
        nz /= nLen;

        const vRad = vx * curDir.x + vy * curDir.y + vz * curDir.z;
        vx -= vRad * curDir.x;
        vy -= vRad * curDir.y;
        vz -= vRad * curDir.z;

        const vOut = vx * nx + vy * ny + vz * nz;
        if (vOut < 0) {
          const impact = -vOut;
          if (impact > collidedImpactSpeed) {
            collidedImpactSpeed = impact;
            collidedKind = obs.kind;
          }
          const restitution = 1.24;
          vx -= restitution * vOut * nx;
          vy -= restitution * vOut * ny;
          vz -= restitution * vOut * nz;
        } else if (!collidedKind) {
          collidedKind = obs.kind;
        }
        continue;
      }

      // Standard cylinder/radial check (trees & fallback rocks without mesh transform)
      const bx = curDir.x * obs.groundR;
      const by = curDir.y * obs.groundR;
      const bz = curDir.z * obs.groundR;
      const ox = obs.dir.x * obs.groundR;
      const oy = obs.dir.y * obs.groundR;
      const oz = obs.dir.z * obs.groundR;

      const dx = bx - ox;
      const dy = by - oy;
      const dz = bz - oz;
      const dist = Math.hypot(dx, dy, dz);
      const minSep = ballRadius + obs.radius;

      if (dist < minSep) {
        // Biome plants are always smashable; trees smash at >= 2x height and rocks/mountains smash at >= 2.5x height
        if (obs.kind === 'plant' || obs.alwaysSmashable || ballDiameter >= obs.height * getObstacleSmashRatio(obs)) {
          obs.destroyed = true;
          if (outSmashedIds) {
            outSmashedIds.push(obs.id);
          }
          const sizeRatio = Math.min(1, obs.height / Math.max(0.1, ballDiameter));
          const slow =
            obs.kind === 'plant' || obs.alwaysSmashable
              ? 1 - 0.015 * Math.min(1, obs.height / Math.max(1, ballDiameter))
              : 1 - 0.06 * sizeRatio * sizeRatio;
          vx *= slow;
          vy *= slow;
          vz *= slow;
          continue;
        }

        collided = true;
        let pushX = dx;
        let pushY = dy;
        let pushZ = dz;
        const radialDot = pushX * obs.dir.x + pushY * obs.dir.y + pushZ * obs.dir.z;
        pushX -= radialDot * obs.dir.x;
        pushY -= radialDot * obs.dir.y;
        pushZ -= radialDot * obs.dir.z;

        let pushLen = Math.hypot(pushX, pushY, pushZ);
        if (pushLen < 1e-6) {
          const ref = Math.abs(obs.dir.y) < 0.9 ? { x: 0, y: 1, z: 0 } : { x: 1, y: 0, z: 0 };
          const fallback = normalizeVec3(crossVec3(ref, obs.dir));
          pushX = fallback.x;
          pushY = fallback.y;
          pushZ = fallback.z;
          pushLen = 1;
        }
        const nx = pushX / pushLen;
        const ny = pushY / pushLen;
        const nz = pushZ / pushLen;

        const targetPos = {
          x: ox + nx * (minSep + 0.005),
          y: oy + ny * (minSep + 0.005),
          z: oz + nz * (minSep + 0.005),
        };
        curDir = normalizeVec3(targetPos);

        const vRad = vx * curDir.x + vy * curDir.y + vz * curDir.z;
        vx -= vRad * curDir.x;
        vy -= vRad * curDir.y;
        vz -= vRad * curDir.z;

        const vOut = vx * nx + vy * ny + vz * nz;
        if (vOut < 0) {
          const impact = -vOut;
          if (impact > collidedImpactSpeed) {
            collidedImpactSpeed = impact;
            collidedKind = obs.kind;
          }
          const restitution = 1.26;
          vx -= restitution * vOut * nx;
          vy -= restitution * vOut * ny;
          vz -= restitution * vOut * nz;
        } else if (!collidedKind) {
          collidedKind = obs.kind;
        }
      }
    }
  }

  return {
    dir: curDir,
    velTan: { x: vx, y: vy, z: vz },
    collided,
    collidedKind,
    collidedImpactSpeed,
  };
}

export interface BallInteractionResult {
  absorbed: boolean;
  winnerIndex: 0 | 1 | -1;
  gainedOrbs: number;
  collided: boolean;
}

export function canAbsorbBall(largerBallRadius: number, smallerBallRadius: number): boolean {
  return (
    largerBallRadius > smallerBallRadius &&
    largerBallRadius + 1e-4 >= smallerBallRadius * ABSORB_MIN_SIZE_RATIO
  );
}

/**
 * Resolves solid ball-vs-ball interactions between two active spheres on the globe:
 * - If larger.ballRadius >= 2 * smaller.ballRadius: smaller is destroyed (`alive = false`) on contact,
 *   larger absorbs half of smaller's collected orbs and grows (`+0.25` radius per orb).
 * - Otherwise: elastic spherical tangent collision pushes both outside `rA + rB`.
 */
export function resolveBallPairInteraction(
  a: CompetingBall,
  b: CompetingBall,
): BallInteractionResult {
  if (!a.alive || !b.alive) {
    return { absorbed: false, winnerIndex: -1, gainedOrbs: 0, collided: false };
  }

  const avgR = (a.radius + b.radius) * 0.5;
  const ax = a.dir.x * avgR;
  const ay = a.dir.y * avgR;
  const az = a.dir.z * avgR;
  const bx = b.dir.x * avgR;
  const by = b.dir.y * avgR;
  const bz = b.dir.z * avgR;

  const dx = bx - ax;
  const dy = by - ay;
  const dz = bz - az;
  const dist = Math.hypot(dx, dy, dz);
  const minSep = a.ballRadius + b.ballRadius;

  if (dist >= minSep) {
    return { absorbed: false, winnerIndex: -1, gainedOrbs: 0, collided: false };
  }

  // Check 2x diameter size predation rule on surface contact (zero bounce gap)
  if (canAbsorbBall(a.ballRadius, b.ballRadius)) {
    const gainedOrbs = b.collectedOrbs * 0.5;
    b.alive = false;
    a.collectedOrbs += gainedOrbs;
    a.ballRadius = applyOrbGrowth(a.ballRadius, gainedOrbs);
    return { absorbed: true, winnerIndex: 0, gainedOrbs, collided: true };
  } else if (canAbsorbBall(b.ballRadius, a.ballRadius)) {
    const gainedOrbs = a.collectedOrbs * 0.5;
    a.alive = false;
    b.collectedOrbs += gainedOrbs;
    b.ballRadius = applyOrbGrowth(b.ballRadius, gainedOrbs);
    return { absorbed: true, winnerIndex: 1, gainedOrbs, collided: true };
  }

  // Elastic collision between comparable-size balls
  const midDir = normalizeVec3({
    x: a.dir.x + b.dir.x,
    y: a.dir.y + b.dir.y,
    z: a.dir.z + b.dir.z,
  });
  let nx = dx;
  let ny = dy;
  let nz = dz;
  const nRad = nx * midDir.x + ny * midDir.y + nz * midDir.z;
  nx -= nRad * midDir.x;
  ny -= nRad * midDir.y;
  nz -= nRad * midDir.z;
  const nLen = Math.hypot(nx, ny, nz);
  if (nLen < 1e-6) {
    const ref = Math.abs(midDir.y) < 0.9 ? { x: 0, y: 1, z: 0 } : { x: 1, y: 0, z: 0 };
    const fb = normalizeVec3(crossVec3(ref, midDir));
    nx = fb.x;
    ny = fb.y;
    nz = fb.z;
  } else {
    nx /= nLen;
    ny /= nLen;
    nz /= nLen;
  }

  const overlap = minSep - dist + 0.03;
  const massA = Math.pow(a.ballRadius, 3);
  const massB = Math.pow(b.ballRadius, 3);
  const totalMass = massA + massB;
  const shareA = massB / totalMass;
  const shareB = massA / totalMass;

  a.dir = normalizeVec3({
    x: ax - nx * overlap * shareA,
    y: ay - ny * overlap * shareA,
    z: az - nz * overlap * shareA,
  });
  b.dir = normalizeVec3({
    x: bx + nx * overlap * shareB,
    y: by + ny * overlap * shareB,
    z: bz + nz * overlap * shareB,
  });

  // Relative velocity along separation normal n (pointing a -> b)
  const relVx = b.velTan.x - a.velTan.x;
  const relVy = b.velTan.y - a.velTan.y;
  const relVz = b.velTan.z - a.velTan.z;
  const relVn = relVx * nx + relVy * ny + relVz * nz;

  if (relVn < 0) {
    const restitution = 0.65;
    const j = -(1 + restitution) * relVn;
    a.velTan.x -= j * shareA * nx;
    a.velTan.y -= j * shareA * ny;
    a.velTan.z -= j * shareA * nz;
    b.velTan.x += j * shareB * nx;
    b.velTan.y += j * shareB * ny;
    b.velTan.z += j * shareB * nz;
  }

  return { absorbed: false, winnerIndex: -1, gainedOrbs: 0, collided: true };
}

/**
 * Reduces a ball's diameter by `diameterLoss` (clamped at starter size BALL_RADIUS_UNITS * 2 = 2.0),
 * keeping its collectedOrbs (and speed boost) consistent with the new size.
 */
export function reduceBallDiameter(ball: CompetingBall, diameterLoss: number): number {
  if (!ball.alive || diameterLoss <= 0) return 0;
  const oldRadius = ball.ballRadius;
  const newRadius = Math.max(BALL_RADIUS_UNITS, oldRadius - diameterLoss * 0.5);
  const actualDiamLoss = (oldRadius - newRadius) * 2;
  if (actualDiamLoss <= 1e-6) return 0;
  ball.ballRadius = newRadius;
  ball.collectedOrbs = estimateOrbsFromRadius(newRadius);
  return actualDiamLoss;
}

/**
 * Halves a ball's diameter (clamped at starter 2.0 diameter), updating collectedOrbs consistently.
 */
export function halveBallDiameter(ball: CompetingBall): boolean {
  if (!ball.alive || ball.ballRadius <= BALL_RADIUS_UNITS + 1e-6) return false;
  const newRadius = Math.max(BALL_RADIUS_UNITS, ball.ballRadius * 0.5);
  ball.ballRadius = newRadius;
  ball.collectedOrbs = estimateOrbsFromRadius(newRadius);
  return true;
}

/**
 * Applies asymmetric collision diameter loss once every 0.5s per colliding pair:
 * - Larger ball loses 0.5 diameter
 * - Smaller ball loses 2.0 diameter
 * - Exact equal-size tie: both lose 0.5 diameter
 */
export function applyCollisionDiameterLoss(
  a: CompetingBall,
  b: CompetingBall,
  elapsedTimeSec: number,
  pairLastChipSec: Map<number, number>,
): { triggered: boolean; lossDiamA: number; lossDiamB: number } {
  if (!a.alive || !b.alive) {
    return { triggered: false, lossDiamA: 0, lossDiamB: 0 };
  }
  const lo = Math.min(a.id, b.id);
  const hi = Math.max(a.id, b.id);
  const pairKey = lo * 65536 + hi;
  const last = pairLastChipSec.get(pairKey);
  if (last !== undefined && elapsedTimeSec - last < BALL_COLLISION_CHIP_COOLDOWN_SEC) {
    return { triggered: false, lossDiamA: 0, lossDiamB: 0 };
  }
  pairLastChipSec.set(pairKey, elapsedTimeSec);

  let reqLossA: number;
  let reqLossB: number;
  if (Math.abs(a.ballRadius - b.ballRadius) < 1e-4) {
    reqLossA = BALL_COLLISION_BIG_LOSS_DIAM;
    reqLossB = BALL_COLLISION_BIG_LOSS_DIAM;
  } else if (a.ballRadius > b.ballRadius) {
    reqLossA = BALL_COLLISION_BIG_LOSS_DIAM;
    reqLossB = BALL_COLLISION_SMALL_LOSS_DIAM;
  } else {
    reqLossA = BALL_COLLISION_SMALL_LOSS_DIAM;
    reqLossB = BALL_COLLISION_BIG_LOSS_DIAM;
  }

  const lossDiamA = reduceBallDiameter(a, reqLossA);
  const lossDiamB = reduceBallDiameter(b, reqLossB);
  return { triggered: true, lossDiamA, lossDiamB };
}

/**
 * Picks a random surface unit direction for an incoming meteor that stays safely clear of all alive player balls.
 */
export function pickSafeMeteorTargetDir(
  playerBalls: readonly { dir: Vec3; ballRadius: number }[],
  meteorRadius: number,
  rng: () => number = Math.random,
): Vec3 {
  let bestCandidate: Vec3 | null = null;
  let bestMinClearance = -Infinity;

  for (let attempt = 0; attempt < 64; attempt++) {
    const u = rng() * 2 - 1;
    const theta = rng() * Math.PI * 2;
    const s = Math.sqrt(1 - u * u);
    const cand: Vec3 = { x: Math.cos(theta) * s, y: u, z: Math.sin(theta) * s };

    let minClearance = Infinity;
    let safe = true;
    for (let i = 0; i < playerBalls.length; i++) {
      const p = playerBalls[i];
      const d = dotVec3(cand, p.dir);
      const chordDist = Math.sqrt(Math.max(0, 2 - 2 * d)) * PLANET_BASE_RADIUS;
      const requiredClear = meteorRadius + p.ballRadius + METEOR_PLAYER_SAFE_MARGIN;
      const clearance = chordDist - requiredClear;
      if (clearance < minClearance) minClearance = clearance;
      if (clearance < 0) safe = false;
    }

    if (safe) {
      return cand;
    }
    if (minClearance > bestMinClearance) {
      bestMinClearance = minClearance;
      bestCandidate = cand;
    }
  }

  return bestCandidate ?? normalizeVec3({ x: -playerBalls[0]?.dir.x || 0, y: 1, z: -playerBalls[0]?.dir.z || 0 });
}

export function computeMeteorSkyStartPos(targetDir: Vec3, meteorRadius: number): Vec3 {
  const groundR = terrainRadiusAt(targetDir.x, targetDir.y, targetDir.z);
  const skyAlt = Math.max(240, meteorRadius * 2.8 + 160) * METEOR_SKY_ALTITUDE_MULTIPLIER;
  const ref: Vec3 = Math.abs(targetDir.y) < 0.9 ? { x: 0, y: 1, z: 0 } : { x: 1, y: 0, z: 0 };
  const tanA = normalizeVec3(crossVec3(ref, targetDir));
  const tanB = normalizeVec3(crossVec3(targetDir, tanA));
  const ang = Math.atan2(targetDir.z, targetDir.x) * 3.7;
  const sideScale = skyAlt * 0.24;
  return {
    x: targetDir.x * (groundR + skyAlt) + (tanA.x * Math.cos(ang) + tanB.x * Math.sin(ang)) * sideScale,
    y: targetDir.y * (groundR + skyAlt) + (tanA.y * Math.cos(ang) + tanB.y * Math.sin(ang)) * sideScale,
    z: targetDir.z * (groundR + skyAlt) + (tanA.z * Math.cos(ang) + tanB.z * Math.sin(ang)) * sideScale,
  };
}

export function createInitialBallState(): BallSimState {
  const dir: Vec3 = { x: 0, y: 0, z: 1 };
  const groundR = terrainRadiusAt(dir.x, dir.y, dir.z);
  return {
    dir,
    radius: groundR + BALL_RADIUS_UNITS,
    ballRadius: BALL_RADIUS_UNITS,
    radialVel: 0,
    velTan: { x: 0, y: 0, z: 0 },
    grounded: true,
    forwardTan: normalizeVec3({ x: 0.24, y: 0.34, z: 0 }),
  };
}

export function createRandomInitialBallState(
  grid?: SpatialColliderGrid,
  rng: () => number = Math.random,
  avoidDirs: Vec3[] = [],
  minAvoidChord = 0,
): BallSimState {
  const nearby: ObstacleCollider[] = [];
  let chosenDir: Vec3 | null = null;
  let chosenGroundR = PLANET_BASE_RADIUS;

  for (let tries = 0; tries < 96; tries++) {
    const u = rng() * 2 - 1;
    const theta = rng() * Math.PI * 2;
    const s = Math.sqrt(Math.max(0, 1 - u * u));
    const dir: Vec3 = {
      x: Math.cos(theta) * s,
      y: u,
      z: Math.sin(theta) * s,
    };
    const groundR = terrainRadiusAt(dir.x, dir.y, dir.z);

    let tooClose = false;
    if (minAvoidChord > 0 && avoidDirs.length > 0) {
      for (let i = 0; i < avoidDirs.length; i++) {
        const av = avoidDirs[i];
        const chord = Math.hypot(dir.x - av.x, dir.y - av.y, dir.z - av.z) * groundR;
        if (chord < minAvoidChord) {
          tooClose = true;
          break;
        }
      }
    }
    if (tooClose) continue;

    let blocked = false;
    if (grid) {
      grid.queryNearby(dir, nearby, 1);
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
    }

    if (!blocked) {
      chosenDir = dir;
      chosenGroundR = groundR;
      break;
    }
  }

  if (!chosenDir) {
    const u = rng() * 2 - 1;
    const theta = rng() * Math.PI * 2;
    const s = Math.sqrt(Math.max(0, 1 - u * u));
    chosenDir = {
      x: Math.cos(theta) * s,
      y: u,
      z: Math.sin(theta) * s,
    };
    chosenGroundR = terrainRadiusAt(chosenDir.x, chosenDir.y, chosenDir.z);
  }

  const ref: Vec3 =
    Math.abs(chosenDir.y) < 0.9 ? { x: 0, y: 1, z: 0 } : { x: 1, y: 0, z: 0 };
  const tanU = normalizeVec3(crossVec3(ref, chosenDir));
  const tanV = normalizeVec3(crossVec3(chosenDir, tanU));
  const heading = rng() * Math.PI * 2;
  const ch = Math.cos(heading);
  const sh = Math.sin(heading);
  const forwardTan = normalizeVec3({
    x: tanU.x * ch + tanV.x * sh,
    y: tanU.y * ch + tanV.y * sh,
    z: tanU.z * ch + tanV.z * sh,
  });

  return {
    dir: chosenDir,
    radius: chosenGroundR + BALL_RADIUS_UNITS,
    ballRadius: BALL_RADIUS_UNITS,
    radialVel: 0,
    velTan: { x: 0, y: 0, z: 0 },
    grounded: true,
    forwardTan,
  };
}

export function computeJoystickOutput(
  dxPx: number,
  dyPx: number,
  maxRadiusPx: number,
): JoystickOutput {
  const dist = Math.hypot(dxPx, dyPx);
  if (dist < 1e-5 || maxRadiusPx <= 0) {
    return { x: 0, y: 0, knobOffsetX: 0, knobOffsetY: 0 };
  }
  const clampedDist = Math.min(dist, maxRadiusPx);
  const scale = clampedDist / dist;
  const knobOffsetX = dxPx * scale;
  const knobOffsetY = dyPx * scale;
  return {
    x: knobOffsetX / maxRadiusPx,
    y: knobOffsetY / maxRadiusPx,
    knobOffsetX,
    knobOffsetY,
  };
}

export interface PhysicsStepInput {
  inputX: number;
  inputY: number;
  camForwardTan: Vec3;
  camRightTan: Vec3;
  dt: number;
  nearbyColliders?: ObstacleCollider[];
  outSmashedTreeIds?: number[];
  collectedOrbs?: number;
}

const GRAVITY = 28.0;
const BASE_MAX_SPEED = 26.0;
const GROUND_DAMPING = 2.5;
const AIR_DAMPING = 0.25;

/**
 * Returns how many orbs are required for a +0.5 diameter (+0.25 radius) step at the given diameter:
 * 1 orb for diameter [0..50), 2 orbs for [50..100), 3 orbs for [100..150), etc.
 */
export function orbsPerGrowthStepAtDiameter(diameter: number): number {
  const tier = Math.floor(Math.max(0, diameter + 1e-7) / GROWTH_TIER_DIAMETER_STEP);
  return 1 + tier;
}

/**
 * Applies orb growth cleanly across 50-diameter boundaries:
 * every 50 units of diameter increases the orbs required per +0.5 diameter growth by +1.
 */
export function applyOrbGrowth(currentRadius: number, orbCount: number): number {
  if (orbCount <= 0) return currentRadius;
  let r = currentRadius;
  let remaining = orbCount;
  while (remaining > 1e-9) {
    const diameter = r * 2;
    const tier = Math.floor(Math.max(0, diameter + 1e-7) / GROWTH_TIER_DIAMETER_STEP);
    const orbsNeeded = 1 + tier;
    const radiusPerOrb = BALL_RADIUS_GROWTH_PER_ORB / orbsNeeded;
    const nextTierRadius = ((tier + 1) * GROWTH_TIER_DIAMETER_STEP) * 0.5;
    const orbsToNextTier = (nextTierRadius - r) / radiusPerOrb;
    if (remaining <= orbsToNextTier + 1e-9) {
      r += remaining * radiusPerOrb;
      break;
    }
    const consume = Math.max(0, orbsToNextTier);
    r = nextTierRadius;
    remaining -= consume;
  }
  return r;
}

/**
 * Exact inverse of applyOrbGrowth from initial BALL_RADIUS_UNITS: computes cumulative orbs needed to reach ballRadius.
 */
export function estimateOrbsFromRadius(ballRadius: number): number {
  if (ballRadius <= BALL_RADIUS_UNITS) return 0;
  let totalOrbs = 0;
  let r = BALL_RADIUS_UNITS;
  while (r < ballRadius - 1e-9) {
    const diameter = r * 2;
    const tier = Math.floor(Math.max(0, diameter + 1e-7) / GROWTH_TIER_DIAMETER_STEP);
    const orbsNeeded = 1 + tier;
    const radiusPerOrb = BALL_RADIUS_GROWTH_PER_ORB / orbsNeeded;
    const nextTierRadius = ((tier + 1) * GROWTH_TIER_DIAMETER_STEP) * 0.5;
    const targetR = Math.min(ballRadius, nextTierRadius);
    totalOrbs += (targetR - r) / radiusPerOrb;
    r = targetR;
  }
  return totalOrbs;
}

/**
 * Minimum distance from collecting ball when respawning a collected energy orb.
 * Scales with ballRadius so giant balls never get orbs respawning inside them.
 */
export function computeOrbMinRespawnDist(ballRadius: number): number {
  return Math.max(45, ballRadius * 2.8 + 25);
}

/**
 * Dynamic sky dome scale factor so even giant cameras stay comfortably inside the sky dome.
 */
export function computeDynamicSkyDomeScale(
  camDistFromCenter: number,
  baseSkyRadius = SKY_PRIMARY_RADIUS,
): number {
  const safeLimit = baseSkyRadius * 0.72;
  if (camDistFromCenter <= safeLimit) return 1.0;
  return camDistFromCenter / safeLimit;
}

/**
 * Size-scaled hunting radius on the planet surface for AI chasing >= 2x smaller prey.
 */
export function computeAIHuntRadius(selfBallRadius: number): number {
  return Math.max(52, 36 + selfBallRadius * 14.0);
}

/**
 * Size-scaled threat awareness radius on the planet surface for AI fleeing >= 2x larger predators.
 * Capped reasonably so fast giant predators can still close in and catch smaller balls.
 */
export function computeAIFleeRadius(selfBallRadius: number, predatorBallRadius: number): number {
  return Math.max(36, Math.min(82, 20 + selfBallRadius * 3.5 + predatorBallRadius * 4.0));
}

export type AIComparableAction = 'avoid' | 'bully' | 'neutral';

/**
 * Evaluates tactical intent against a comparable (<2x) rival ball knowing that
 * collisions strip -0.5 diameter from the larger ball and -2.0 diameter from the smaller ball:
 * - Smaller ball avoids larger rivals (or equal grown rivals) to prevent -2.0 bleed
 * - Noticeably larger ball (>= 1.25x, rival > starter size) can aggressively chip rival into 2x crush range
 */
export function evaluateComparableRivalIntent(
  selfBallRadius: number,
  otherBallRadius: number,
): AIComparableAction {
  if (otherBallRadius > selfBallRadius + 0.04) {
    return 'avoid';
  }
  if (Math.abs(otherBallRadius - selfBallRadius) <= 0.18 && selfBallRadius >= BALL_RADIUS_UNITS + 0.6) {
    return 'avoid';
  }
  if (selfBallRadius >= otherBallRadius * 1.25 && otherBallRadius >= BALL_RADIUS_UNITS + 0.4) {
    return 'bully';
  }
  return 'neutral';
}

const AI_WHISKER_ANGLES = [0, 0.46, -0.46, 0.94, -0.94, 1.48, -1.48, 2.08, -2.08];
const _obsTxScratch: number[] = [];
const _obsTyScratch: number[] = [];
const _obsTzScratch: number[] = [];
const _obsCorridorScratch: number[] = [];

/**
 * Fixed 60 FPS hardware rAF gate helper:
 * Allows Windows DWM compositor jitter without dropping 60Hz frames,
 * while throttling 120Hz/144Hz/240Hz PC displays cleanly to locked 60 FPS (or 30 FPS).
 */
export function advanceFixedFpsGate(
  nowMs: number,
  nextDueMs: number,
  frameIntervalMs = TARGET_FRAME_INTERVAL_MS,
): { shouldRender: boolean; nextDueMs: number } {
  if (nextDueMs <= 0) {
    return { shouldRender: true, nextDueMs: nowMs + frameIntervalMs };
  }
  const remaining = nextDueMs - nowMs;
  const jitterSlackMs = Math.min(4.0, frameIntervalMs * 0.24);
  if (remaining > jitterSlackMs) {
    return { shouldRender: false, nextDueMs };
  }
  let next = nextDueMs + frameIntervalMs;
  if (next < nowMs - frameIntervalMs * 0.5) {
    next = nowMs + frameIntervalMs;
  }
  return { shouldRender: true, nextDueMs: next };
}

/**
 * Evaluates multiple tangent corridor directions around goalTan so growing AI balls
 * cleanly steer around wide tree/rock clusters instead of deadlocking in local minima.
 */
export function computeAISmartSteer(
  dir: Vec3,
  groundR: number,
  ballRadius: number,
  velTan: Vec3,
  goalTan: Vec3,
  nearbyColliders: readonly ObstacleCollider[],
  avoidBias: 1 | -1,
): Vec3 {
  const aiDiam = ballRadius * 2;
  const lookahead = 12.0 + ballRadius * 1.65;

  const sideRef = normalizeVec3(crossVec3(dir, goalTan));
  const vLen = Math.hypot(velTan.x, velTan.y, velTan.z);
  const vNormX = vLen > 0.25 ? velTan.x / vLen : goalTan.x;
  const vNormY = vLen > 0.25 ? velTan.y / vLen : goalTan.y;
  const vNormZ = vLen > 0.25 ? velTan.z / vLen : goalTan.z;

  // Pre-extract blocking obstacles in local tangent space into reusable zero-GC scratch arrays
  _obsTxScratch.length = 0;
  _obsTyScratch.length = 0;
  _obsTzScratch.length = 0;
  _obsCorridorScratch.length = 0;
  for (let k = 0; k < nearbyColliders.length; k++) {
    const obs = nearbyColliders[k];
    if (obs.destroyed || obs.kind === 'plant' || obs.alwaysSmashable) continue;
    if (aiDiam >= obs.height * getObstacleSmashRatio(obs)) continue;
    if (groundR > obs.groundR + obs.height) continue;

    let tx = (obs.dir.x - dir.x) * PLANET_BASE_RADIUS;
    let ty = (obs.dir.y - dir.y) * PLANET_BASE_RADIUS;
    let tz = (obs.dir.z - dir.z) * PLANET_BASE_RADIUS;
    const radDot = tx * dir.x + ty * dir.y + tz * dir.z;
    tx -= radDot * dir.x;
    ty -= radDot * dir.y;
    tz -= radDot * dir.z;

    const foot = obs.kind === 'rock' ? obs.radius * 0.72 : obs.radius;
    const corridor = ballRadius + foot + 1.25;
    if (tx * tx + ty * ty + tz * tz > (lookahead + corridor) * (lookahead + corridor)) {
      continue;
    }
    _obsTxScratch.push(tx);
    _obsTyScratch.push(ty);
    _obsTzScratch.push(tz);
    _obsCorridorScratch.push(corridor);
  }

  if (_obsTxScratch.length === 0) {
    return goalTan;
  }

  let bestScore = -Infinity;
  let bestX = goalTan.x;
  let bestY = goalTan.y;
  let bestZ = goalTan.z;

  for (let a = 0; a < AI_WHISKER_ANGLES.length; a++) {
    const ang = AI_WHISKER_ANGLES[a];
    const cosA = Math.cos(ang);
    const sinA = Math.sin(ang);
    const cx = goalTan.x * cosA + sideRef.x * sinA;
    const cy = goalTan.y * cosA + sideRef.y * sinA;
    const cz = goalTan.z * cosA + sideRef.z * sinA;

    let score = cosA * 1.45 + (cx * vNormX + cy * vNormY + cz * vNormZ) * 0.24;
    if (ang * avoidBias > 0) score += 0.03;

    for (let o = 0; o < _obsTxScratch.length; o++) {
      const tx = _obsTxScratch[o];
      const ty = _obsTyScratch[o];
      const tz = _obsTzScratch[o];
      const corridor = _obsCorridorScratch[o];
      const proj = tx * cx + ty * cy + tz * cz;
      if (proj <= -corridor * 0.35 || proj >= lookahead) continue;

      const distSq = tx * tx + ty * ty + tz * tz;
      const perpSq = Math.max(0, distSq - proj * proj);
      if (perpSq < corridor * corridor) {
        const perpDist = Math.sqrt(perpSq);
        const depthFactor = 1 - Math.max(0, proj - corridor * 0.4) / lookahead;
        const radialFactor = 1 - perpDist / corridor;
        score -= (0.65 + depthFactor * 2.8) * (0.45 + radialFactor * 0.9);
      }
    }

    if (score > bestScore) {
      bestScore = score;
      bestX = cx;
      bestY = cy;
      bestZ = cz;
    }
  }

  return normalizeVec3({ x: bestX, y: bestY, z: bestZ });
}

/**
 * Computes the rain falling ceiling height above terrain base based on the largest ball on the map.
 */
export function computeRainCeilingHeight(maxBallRadius: number): number {
  const maxBallDiameter = Math.max(2, maxBallRadius * 2);
  return Math.max(460, maxBallDiameter * 2.1 + 320);
}

/**
 * Deterministically picks a distinct grass-biome location on the globe for each 1-minute interval,
 * ensuring the storm relocates across grass biomes every 60 seconds and stays identical in multiplayer.
 */
export function getStormDirForMinute(minuteIndex: number): Vec3 {
  const targetSlot = Math.max(0, Math.floor(minuteIndex));

  const pickGrassSlot = (slot: number, prev: Vec3 | null): Vec3 => {
    if (slot === 0) {
      // Check preferred grass-biome spots near spawn first so rain is visible on grass early
      const nearSpawnGrassCandidates: Vec3[] = [
        normalizeVec3({ x: -0.32, y: -0.1, z: 0.942 }),
        normalizeVec3({ x: 0.0, y: -0.26, z: 0.965 }),
        normalizeVec3({ x: -0.38, y: 0.14, z: 0.914 }),
      ];
      for (const c of nearSpawnGrassCandidates) {
        const h = terrainHeightAt(c.x, c.y, c.z);
        if (getBiomeWeights(c.x, c.y, c.z, h).grass >= 0.8) {
          return c;
        }
      }
    }

    let s = ((slot + 1) * 2654435761 + 918273) % 2147483647;
    if (s <= 0) s += 2147483646;
    const nextRand = (): number => {
      s = (s * 16807) % 2147483647;
      return (s - 1) / 2147483646;
    };
    let best: Vec3 | null = null;
    let bestGrass = -1;
    for (let i = 0; i < 64; i++) {
      const u = nextRand() * 2 - 1;
      const theta = nextRand() * Math.PI * 2;
      const rXZ = Math.sqrt(1 - u * u);
      const cand: Vec3 = { x: Math.cos(theta) * rXZ, y: u, z: Math.sin(theta) * rXZ };
      if (prev && dotVec3(cand, prev) > 0.88) continue;
      const elev = terrainHeightAt(cand.x, cand.y, cand.z);
      const bw = getBiomeWeights(cand.x, cand.y, cand.z, elev);
      if (bw.grass >= 0.8) {
        return cand;
      }
      if (bw.grass > bestGrass) {
        bestGrass = bw.grass;
        best = cand;
      }
    }
    return best ?? normalizeVec3({ x: -0.32, y: -0.1, z: 0.942 });
  };

  let curr = pickGrassSlot(0, null);
  for (let k = 1; k <= targetSlot; k++) {
    curr = pickGrassSlot(k, curr);
  }
  return curr;
}

export interface ShadowQualityTier {
  tierIndex: 0 | 1 | 2 | 3;
  plants: boolean;
  propsAndOtherBalls: boolean;
  selfBall: boolean;
}

/**
 * Diameter-based shadow LOD thresholds requested for performance at large ball sizes:
 * - < 50: all shadows (plants, trees, rocks, other balls, self ball)
 * - 50..149.9: plant shadows off; trees, rocks, other balls, and self ball stay on
 * - 150..249.9: only player's own ball keeps its shadow
 * - >= 250: all shadows disabled
 */
export function getShadowQualityTier(ballDiameter: number): ShadowQualityTier {
  if (ballDiameter >= 250) {
    return { tierIndex: 3, plants: false, propsAndOtherBalls: false, selfBall: false };
  }
  if (ballDiameter >= 150) {
    return { tierIndex: 2, plants: false, propsAndOtherBalls: false, selfBall: true };
  }
  if (ballDiameter >= 50) {
    return { tierIndex: 1, plants: false, propsAndOtherBalls: true, selfBall: true };
  }
  return { tierIndex: 0, plants: true, propsAndOtherBalls: true, selfBall: true };
}

/**
 * Tiered orthographic shadow half-extent covering from starter balls up to giant spheres
 * so cast shadows never clip or flicker across sizes.
 */
export function selectShadowTierHalfExtent(ballRadius: number): number {
  if (ballRadius < 6) return 92;
  if (ballRadius < 18) return 148;
  if (ballRadius < 42) return 224;
  if (ballRadius < 88) return 360;
  if (ballRadius < 165) return 560;
  if (ballRadius < 290) return 860;
  return Math.ceil((ballRadius * 3.0) / 100) * 100;
}

/**
 * Quantizes an orthographic directional-light target position onto the shadow map's texel grid
 * in light space, eliminating shadow-edge shimmering/crawling as the player moves.
 */
export function snapShadowTargetToTexelGrid(
  target: Vec3,
  sunDir: Vec3,
  frustumHalf: number,
  mapSize: number,
): Vec3 {
  const texelWorld = (2 * frustumHalf) / Math.max(1, mapSize);
  const upRef: Vec3 = Math.abs(sunDir.y) < 0.999 ? { x: 0, y: 1, z: 0 } : { x: 0, y: 0, z: 1 };
  const lightRight = normalizeVec3(crossVec3(upRef, sunDir));
  const lightUp = normalizeVec3(crossVec3(sunDir, lightRight));

  const u = Math.round(dotVec3(target, lightRight) / texelWorld) * texelWorld;
  const v = Math.round(dotVec3(target, lightUp) / texelWorld) * texelWorld;
  const w = dotVec3(target, sunDir);

  return {
    x: lightRight.x * u + lightUp.x * v + sunDir.x * w,
    y: lightRight.y * u + lightUp.y * v + sunDir.y * w,
    z: lightRight.z * u + lightUp.z * v + sunDir.z * w,
  };
}

/** Speed scales linearly: +0.1 speed per collected orb */
export function computeBallMaxSpeed(
  ballRadius: number,
  collectedOrbs?: number,
  baseSpeed = BASE_MAX_SPEED,
): number {
  const orbs =
    collectedOrbs !== undefined
      ? Math.max(0, collectedOrbs)
      : estimateOrbsFromRadius(ballRadius);
  return baseSpeed + orbs * SPEED_BOOST_PER_ORB;
}

export function computeBallAccelMultiplier(ballRadius: number): number {
  const growth = Math.max(0, ballRadius - BALL_RADIUS_UNITS);
  return 1 + Math.min(1.6, Math.sqrt(growth) * 0.22 + growth * 0.04);
}

export function stepBallPhysics(
  state: BallSimState,
  input: PhysicsStepInput,
): {
  state: BallSimState;
  displacement: Vec3;
  surfaceNormal: Vec3;
  collided: boolean;
  collidedKind: ObstacleKind | null;
  collidedImpactSpeed: number;
} {
  const dt = Math.min(Math.max(input.dt, 0), 0.05);
  const oldDir = state.dir;
  const ballR = state.ballRadius;
  const maxSpeed = computeBallMaxSpeed(ballR, input.collectedOrbs, BASE_MAX_SPEED);

  const fwdRaw = {
    x: input.camForwardTan.x - dotVec3(input.camForwardTan, oldDir) * oldDir.x,
    y: input.camForwardTan.y - dotVec3(input.camForwardTan, oldDir) * oldDir.y,
    z: input.camForwardTan.z - dotVec3(input.camForwardTan, oldDir) * oldDir.z,
  };
  const fwd = normalizeVec3(fwdRaw);
  const right = normalizeVec3(crossVec3(fwd, oldDir));

  // Soften left/right turning sensitivity slightly to make steering smoother and less twitchy
  const steerSens = 0.78;
  const steerX = input.inputX * steerSens;
  const driveDirX = fwd.x * -input.inputY + right.x * steerX;
  const driveDirY = fwd.y * -input.inputY + right.y * steerX;
  const driveDirZ = fwd.z * -input.inputY + right.z * steerX;
  const inputMag = Math.min(1, Math.hypot(steerX, input.inputY));

  const normal = terrainNormalAt(oldDir.x, oldDir.y, oldDir.z);

  let vx = state.velTan.x;
  let vy = state.velTan.y;
  let vz = state.velTan.z;

  if (inputMag > 0.01) {
    const controlScale = state.grounded ? 1.0 : 0.72;
    const driveLen = Math.hypot(driveDirX, driveDirY, driveDirZ) || 1;
    const dxNorm = driveDirX / driveLen;
    const dyNorm = driveDirY / driveLen;
    const dzNorm = driveDirZ / driveLen;

    // Lateral steering grip: damp sideways drift perpendicular to desired heading smoothly
    const vAlong = vx * dxNorm + vy * dyNorm + vz * dzNorm;
    const latX = vx - dxNorm * vAlong;
    const latY = vy - dyNorm * vAlong;
    const latZ = vz - dzNorm * vAlong;
    const latGrip = Math.exp(-3.8 * inputMag * controlScale * dt);
    vx = dxNorm * vAlong + latX * latGrip;
    vy = dyNorm * vAlong + latY * latGrip;
    vz = dzNorm * vAlong + latZ * latGrip;

    // Equilibrium speed before clamp = 1.2 * maxSpeed so ball genuinely reaches full +0.1/orb top speed
    const accelBoost = computeBallAccelMultiplier(ballR);
    const driveAccel = maxSpeed * GROUND_DAMPING * 1.2 * accelBoost * controlScale;
    vx += dxNorm * driveAccel * inputMag * dt;
    vy += dyNorm * driveAccel * inputMag * dt;
    vz += dzNorm * driveAccel * inputMag * dt;
  }

  if (state.grounded) {
    const nDotUp = dotVec3(normal, oldDir);
    const slopePushX = GRAVITY * (nDotUp * normal.x - oldDir.x);
    const slopePushY = GRAVITY * (nDotUp * normal.y - oldDir.y);
    const slopePushZ = GRAVITY * (nDotUp * normal.z - oldDir.z);
    const slopeUp = slopePushX * oldDir.x + slopePushY * oldDir.y + slopePushZ * oldDir.z;
    vx += (slopePushX - slopeUp * oldDir.x) * 0.42 * dt;
    vy += (slopePushY - slopeUp * oldDir.y) * 0.42 * dt;
    vz += (slopePushZ - slopeUp * oldDir.z) * 0.42 * dt;
  }

  const damp = Math.exp(-(state.grounded ? GROUND_DAMPING : AIR_DAMPING) * dt);
  vx *= damp;
  vy *= damp;
  vz *= damp;

  const speed = Math.hypot(vx, vy, vz);
  if (speed > maxSpeed) {
    const s = maxSpeed / speed;
    vx *= s;
    vy *= s;
    vz *= s;
  }

  const dispX = vx * dt;
  const dispY = vy * dt;
  const dispZ = vz * dt;
  const arcDist = Math.hypot(dispX, dispY, dispZ);
  const currentRadius = Math.max(PLANET_BASE_RADIUS, state.radius);

  let newDir = oldDir;
  if (arcDist > 1e-7) {
    newDir = normalizeVec3({
      x: oldDir.x * currentRadius + dispX,
      y: oldDir.y * currentRadius + dispY,
      z: oldDir.z * currentRadius + dispZ,
    });
  }

  let transportedVel =
    arcDist > 1e-7
      ? (() => {
          const rotSpeed = Math.hypot(vx, vy, vz);
          if (rotSpeed < 1e-7) return { x: 0, y: 0, z: 0 };
          const dirVel = parallelTransport(
            { x: vx / rotSpeed, y: vy / rotSpeed, z: vz / rotSpeed },
            oldDir,
            newDir,
          );
          return {
            x: dirVel.x * rotSpeed,
            y: dirVel.y * rotSpeed,
            z: dirVel.z * rotSpeed,
          };
        })()
      : { x: vx, y: vy, z: vz };

  let collided = false;
  let collidedKind: ObstacleKind | null = null;
  let collidedImpactSpeed = 0;
  if (input.nearbyColliders && input.nearbyColliders.length > 0) {
    const colRes = resolveObstacleCollisions(
      newDir,
      currentRadius,
      ballR,
      transportedVel,
      input.nearbyColliders,
      input.outSmashedTreeIds,
    );
    newDir = colRes.dir;
    transportedVel = colRes.velTan;
    collided = colRes.collided;
    collidedKind = colRes.collidedKind;
    collidedImpactSpeed = colRes.collidedImpactSpeed;
  }

  const finalDisp =
    arcDist > 1e-7
      ? {
          x: (newDir.x - oldDir.x) * currentRadius,
          y: (newDir.y - oldDir.y) * currentRadius,
          z: (newDir.z - oldDir.z) * currentRadius,
        }
      : { x: 0, y: 0, z: 0 };

  const newForwardTan =
    arcDist > 1e-7 ? parallelTransport(state.forwardTan, oldDir, newDir) : state.forwardTan;

  const groundR = terrainRadiusAt(newDir.x, newDir.y, newDir.z);
  const targetR = groundR + ballR;
  const newNormal = terrainNormalAt(newDir.x, newDir.y, newDir.z);

  const speedSq =
    transportedVel.x * transportedVel.x +
    transportedVel.y * transportedVel.y +
    transportedVel.z * transportedVel.z;
  const effectiveGravity = GRAVITY + speedSq / Math.max(100, currentRadius);

  let newRadius = state.radius + state.radialVel * dt;
  let newRadialVel = state.radialVel - effectiveGravity * dt;
  let grounded = false;

  const hugSnap =
    state.grounded && state.radialVel <= 0.05
      ? Math.max(0.45, arcDist * 0.95 + 0.25)
      : 0.45;

  if (state.grounded && newRadius <= targetR + hugSnap) {
    newRadius = targetR;
    newRadialVel = 0;
    grounded = true;
  } else if (newRadius <= targetR) {
    newRadius = targetR;
    newRadialVel = 0;
    grounded = true;
  }

  return {
    state: {
      dir: newDir,
      radius: newRadius,
      ballRadius: ballR,
      radialVel: newRadialVel,
      velTan: transportedVel,
      grounded,
      forwardTan: newForwardTan,
    },
    displacement: finalDisp,
    surfaceNormal: newNormal,
    collided,
    collidedKind,
    collidedImpactSpeed,
  };
}

/**
 * Computes 1-based size rank (1 = largest / tied for largest) among all alive competitors.
 * Uses a 1e-3 epsilon so 3-decimal multiplayer quantization does not cause rank jitter on ties.
 */
export function computePlayerSizeRank(
  selfBallRadius: number,
  otherAliveRadii: readonly number[],
): number {
  let largerCount = 0;
  for (let i = 0; i < otherAliveRadii.length; i++) {
    if (otherAliveRadii[i] > selfBallRadius + 1e-3) {
      largerCount++;
    }
  }
  return 1 + largerCount;
}

/**
 * Formats a 1-based rank into an English ordinal string (e.g. 1st, 2nd, 3rd, 4th, 11th, 21st, 46th).
 */
export function formatOrdinalRank(rank: number): string {
  const n = Math.max(1, Math.floor(rank));
  const mod100 = n % 100;
  if (mod100 >= 11 && mod100 <= 13) {
    return `${n}th`;
  }
  switch (n % 10) {
    case 1:
      return `${n}st`;
    case 2:
      return `${n}nd`;
    case 3:
      return `${n}rd`;
    default:
      return `${n}th`;
  }
}

/**
 * Formats collected orbs with at most 1 decimal digit (e.g. 123.4 instead of 123.45678).
 */
export function formatOrbCount(orbs: number): string {
  const clean = Number.isFinite(orbs) ? Math.max(0, orbs) : 0;
  const rounded = Math.round(clean * 10) / 10;
  if (Math.abs(rounded - Math.round(rounded)) < 1e-6) {
    return Math.round(rounded).toString();
  }
  return rounded.toFixed(1);
}

/**
 * Returns true when directional player input exceeds deadzone to begin an idle match.
 */
export function hasMovementInput(inputX: number, inputY: number): boolean {
  return Math.hypot(inputX, inputY) > 0.02;
}

/**
 * Returns true when the player is alive in an active match and no rival balls remain.
 */
export function shouldTriggerLastBallVictory(params: {
  playerAlive: boolean;
  awaitingFirstMove: boolean;
  victoryActive: boolean;
  aliveCompetitorsCount: number;
  wasDefeated?: boolean;
}): boolean {
  return (
    params.playerAlive &&
    !params.awaitingFirstMove &&
    !params.victoryActive &&
    !params.wasDefeated &&
    params.aliveCompetitorsCount <= 0
  );
}


