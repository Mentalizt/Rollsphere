import * as THREE from 'three';
import {
  PLANT_MAX_HEIGHT,
  PLANT_MIN_HEIGHT,
  ROCK_MAX_HEIGHT,
  ROCK_MIN_HEIGHT,
  TREE_MAX_HEIGHT,
  TREE_MIN_HEIGHT,
} from './constants.ts';
import {
  getBiomeWeights,
  type ObstacleCollider,
  terrainHeightAt,
  terrainRadiusAt,
  terrainSlopeDegAt,
  type Vec3,
} from './terrainMath.ts';

function seededRandom(seed: number): () => number {
  let s = seed % 2147483647;
  if (s <= 0) s += 2147483646;
  return () => {
    s = (s * 16807) % 2147483647;
    return (s - 1) / 2147483646;
  };
}

function normalizeHeightToUnit(geo: THREE.BufferGeometry): THREE.BufferGeometry {
  geo.computeBoundingBox();
  const bb = geo.boundingBox!;
  const minY = bb.min.y;
  const spanY = Math.max(1e-4, bb.max.y - minY);
  geo.translate(0, -minY, 0);
  geo.scale(1 / spanY, 1 / spanY, 1 / spanY);
  geo.computeVertexNormals();
  return geo;
}

export interface RockCollisionData {
  verts: [number, number, number][];
  triangles: Float32Array;
}

function extractRockCollisionData(geo: THREE.BufferGeometry): RockCollisionData {
  const attr = geo.attributes.position as THREE.BufferAttribute;
  const verts: [number, number, number][] = [];
  for (let i = 0; i < attr.count; i++) {
    verts.push([attr.getX(i), attr.getY(i), attr.getZ(i)]);
  }
  const idx = geo.index;
  const triCount = idx ? Math.floor(idx.count / 3) : Math.floor(attr.count / 3);
  const triangles = new Float32Array(triCount * 9);
  for (let t = 0; t < triCount; t++) {
    const i0 = idx ? idx.getX(t * 3) : t * 3;
    const i1 = idx ? idx.getX(t * 3 + 1) : t * 3 + 1;
    const i2 = idx ? idx.getX(t * 3 + 2) : t * 3 + 2;
    triangles[t * 9 + 0] = attr.getX(i0);
    triangles[t * 9 + 1] = attr.getY(i0);
    triangles[t * 9 + 2] = attr.getZ(i0);
    triangles[t * 9 + 3] = attr.getX(i1);
    triangles[t * 9 + 4] = attr.getY(i1);
    triangles[t * 9 + 5] = attr.getZ(i1);
    triangles[t * 9 + 6] = attr.getX(i2);
    triangles[t * 9 + 7] = attr.getY(i2);
    triangles[t * 9 + 8] = attr.getZ(i2);
  }
  return { verts, triangles };
}

export function createRockMeshesAndCollisionData(): {
  grassRockGeo: THREE.BufferGeometry;
  snowRockGeo: THREE.BufferGeometry;
  desertRockGeo: THREE.BufferGeometry;
  grassRockData: RockCollisionData;
  snowRockData: RockCollisionData;
  desertRockData: RockCollisionData;
} {
  // 4A. Grass Rock: Rounded weathered granite boulder with a slightly flared ground-planted base
  const rawGrassRock = new THREE.IcosahedronGeometry(0.5, 2);
  const grPos = rawGrassRock.attributes.position as THREE.BufferAttribute;
  for (let i = 0; i < grPos.count; i++) {
    const x = grPos.getX(i);
    const y = grPos.getY(i);
    const z = grPos.getZ(i);
    const smoothCrag =
      1 + 0.11 * Math.sin(x * 5.8 + y * 4.2) + 0.08 * Math.cos(z * 5.4 - x * 3.7);
    const rXZ = Math.hypot(x, z);
    const lowerT = y < 0 ? Math.min(1, -y / 0.5) : 0;
    const baseFlare =
      y < 0 && rXZ > 0.04
        ? Math.min(1.65, Math.max(1.0, (0.50 + lowerT * 0.12) / rXZ))
        : 1.0;
    const outY = y < -0.34 ? -0.34 + (y + 0.34) * 0.14 : y;
    grPos.setXYZ(
      i,
      x * smoothCrag * 1.12 * baseFlare,
      outY * smoothCrag,
      z * smoothCrag * baseFlare,
    );
  }
  const grassRockGeo = normalizeHeightToUnit(rawGrassRock);
  const grassRockData = extractRockCollisionData(grassRockGeo);

  // 4B. Snow Rock: Jagged angular alpine ice-crag spire with an outward-flared footing
  const rawSnowRock = new THREE.DodecahedronGeometry(0.48, 1);
  const srPos = rawSnowRock.attributes.position as THREE.BufferAttribute;
  for (let i = 0; i < srPos.count; i++) {
    const x = srPos.getX(i);
    const y = srPos.getY(i);
    const z = srPos.getZ(i);
    const rXZ = Math.hypot(x, z);
    const lowerT = y < 0 ? Math.min(1, -y / 0.48) : 0;
    const taper =
      y > 0
        ? Math.max(0.35, 1.0 - y * 0.72)
        : rXZ > 0.04
          ? Math.min(1.72, Math.max(1.08, (0.48 + lowerT * 0.14) / rXZ))
          : 1.08;
    const shard = 1 + 0.22 * Math.sin(x * 9.5 + z * 8.1) + 0.12 * Math.cos(y * 11.0);
    const outY =
      y > 0 ? y * 1.28 : (y < -0.30 ? -0.30 + (y + 0.30) * 0.16 : y) * 0.85;
    srPos.setXYZ(i, x * taper * shard, outY, z * taper * shard);
  }
  const snowRockGeo = normalizeHeightToUnit(rawSnowRock);
  const snowRockData = extractRockCollisionData(snowRockGeo);

  // 4C. Desert Rock: Terraced flat-topped sandstone canyon mesa with a flared base skirt
  const rawDesertRock = new THREE.CylinderGeometry(0.36, 0.58, 1.0, 9, 4);
  const drPos = rawDesertRock.attributes.position as THREE.BufferAttribute;
  for (let i = 0; i < drPos.count; i++) {
    const x = drPos.getX(i);
    const y = drPos.getY(i);
    const z = drPos.getZ(i);
    const strataFade = y < -0.25 ? Math.max(0.15, (y + 0.5) / 0.25) : 1.0;
    const baseFlare = y < 0 ? 1 + Math.min(1, -y / 0.5) * 0.22 : 1.0;
    const strataStep =
      1 + strataFade * 0.16 * Math.sin(y * 16.0) + 0.12 * Math.cos(Math.atan2(z, x) * 3.0);
    drPos.setXYZ(i, x * strataStep * baseFlare, y, z * strataStep * baseFlare);
  }
  const desertRockGeo = normalizeHeightToUnit(rawDesertRock);
  const desertRockData = extractRockCollisionData(desertRockGeo);

  return {
    grassRockGeo,
    snowRockGeo,
    desertRockGeo,
    grassRockData,
    snowRockData,
    desertRockData,
  };
}

/**
 * Generates deterministic world obstacle colliders shared identically between
 * the browser engine and the authoritative multiplayer server.
 */
export function generateWorldCollidersOnly(): ObstacleCollider[] {
  const rocks = createRockMeshesAndCollisionData();
  const colliders: ObstacleCollider[] = [];
  const rand = seededRandom(8421);

  const maxGrassOak = 240;
  const maxGrassBirch = 150;
  const maxGrassWillow = 130;
  const maxGrassCypress = 150;
  const maxSnowPines = 280;
  const maxCacti = 220;
  const maxGrassRocks = 180;
  const maxSnowRocks = 140;
  const maxDesertRocks = 140;
  const maxPerPlantModel = 120;

  const plantCounts = new Array<number>(15).fill(0);
  let oakCount = 0;
  let birchCount = 0;
  let willowCount = 0;
  let cypressCount = 0;
  let snowCount = 0;
  let cactiCount = 0;
  let grassRockCount = 0;
  let snowRockCount = 0;
  let desertRockCount = 0;
  let colliderId = 1;

  const up = new THREE.Vector3(0, 1, 0);
  const dir = new THREE.Vector3();
  const quat = new THREE.Quaternion();
  const spinQuat = new THREE.Quaternion();
  const pos = new THREE.Vector3();
  const axX = new THREE.Vector3();
  const axY = new THREE.Vector3();
  const axZ = new THREE.Vector3();

  const computeRockBroadphaseHorizRadius = (
    verts: [number, number, number][],
    sx: number,
    sz: number,
  ): number => {
    let maxDistSq = 0;
    for (let i = 0; i < verts.length; i++) {
      const [vx, , vz] = verts[i];
      const dx = vx * sx;
      const dz = vz * sz;
      const dSq = dx * dx + dz * dz;
      if (dSq > maxDistSq) maxDistSq = dSq;
    }
    return Math.sqrt(maxDistSq);
  };

  const isTooClose = (d: Vec3, approxR: number, minPad: number): boolean => {
    for (let i = Math.max(0, colliders.length - 110); i < colliders.length; i++) {
      const c = colliders[i];
      if (c.kind === 'plant') continue;
      const dot = d.x * c.dir.x + d.y * c.dir.y + d.z * c.dir.z;
      if (dot > 0.994) {
        const chord = Math.hypot(d.x - c.dir.x, d.y - c.dir.y, d.z - c.dir.z) * c.groundR;
        if (chord < minPad + approxR + c.radius) return true;
      }
    }
    return false;
  };

  const totalAttempts = 9200;
  for (let attempt = 0; attempt < totalAttempts; attempt++) {
    if (
      oakCount >= maxGrassOak &&
      birchCount >= maxGrassBirch &&
      willowCount >= maxGrassWillow &&
      cypressCount >= maxGrassCypress &&
      snowCount >= maxSnowPines &&
      cactiCount >= maxCacti &&
      grassRockCount >= maxGrassRocks &&
      snowRockCount >= maxSnowRocks &&
      desertRockCount >= maxDesertRocks
    ) {
      break;
    }

    if (attempt < 96) {
      const ang = (attempt / 96) * Math.PI * 2 + (rand() - 0.5) * 0.24;
      const distAngle = 0.072 + rand() * 0.18;
      const s = Math.sin(distAngle);
      dir.set(Math.cos(ang) * s, Math.sin(ang) * s, Math.cos(distAngle)).normalize();
    } else {
      const u = rand() * 2 - 1;
      const theta = rand() * Math.PI * 2;
      const s = Math.sqrt(1 - u * u);
      dir.set(Math.cos(theta) * s, u, Math.sin(theta) * s).normalize();
    }

    if (dir.z > 0.998) continue;

    const elev = terrainHeightAt(dir.x, dir.y, dir.z);
    const slope = terrainSlopeDegAt(dir.x, dir.y, dir.z);
    const biome = getBiomeWeights(dir.x, dir.y, dir.z, elev);
    const groundR = terrainRadiusAt(dir.x, dir.y, dir.z);

    const domBiome: 'snow' | 'desert' | 'grass' =
      biome.snow >= biome.grass && biome.snow >= biome.desert
        ? 'snow'
        : biome.desert >= biome.grass && biome.desert >= biome.snow
          ? 'desert'
          : 'grass';

    const wantRock = rand() < 0.28 || slope > 18;

    if (wantRock) {
      const rockHeight =
        attempt < 24
          ? 5.2 + rand() * 7.5
          : ROCK_MIN_HEIGHT + Math.pow(rand(), 1.35) * (ROCK_MAX_HEIGHT - ROCK_MIN_HEIGHT);
      const sx = rockHeight * (0.72 + rand() * 0.45);
      const sy = rockHeight;
      const sz = rockHeight * (0.72 + rand() * 0.45);

      if (domBiome === 'desert' && desertRockCount < maxDesertRocks) {
        const broadphaseR = computeRockBroadphaseHorizRadius(rocks.desertRockData.verts, sx, sz);
        if (isTooClose({ x: dir.x, y: dir.y, z: dir.z }, broadphaseR, 7.5)) continue;
        pos.copy(dir).multiplyScalar(groundR - 0.08 * sy - 1.0);
        quat.setFromUnitVectors(up, dir);
        spinQuat.setFromAxisAngle(dir, rand() * Math.PI * 2);
        quat.premultiply(spinQuat);
        rand();
        rand();
        axX.set(1, 0, 0).applyQuaternion(quat).normalize();
        axY.set(0, 1, 0).applyQuaternion(quat).normalize();
        axZ.set(0, 0, 1).applyQuaternion(quat).normalize();
        const id = colliderId++;
        desertRockCount++;
        colliders.push({
          id,
          kind: 'rock',
          dir: { x: dir.x, y: dir.y, z: dir.z },
          groundR,
          radius: broadphaseR,
          height: sy,
          rockTransform: {
            basePos: { x: pos.x, y: pos.y, z: pos.z },
            axisX: { x: axX.x, y: axX.y, z: axX.z },
            axisY: { x: axY.x, y: axY.y, z: axY.z },
            axisZ: { x: axZ.x, y: axZ.y, z: axZ.z },
            scale: { x: sx, y: sy, z: sz },
            triangles: rocks.desertRockData.triangles,
          },
        });
        continue;
      } else if (domBiome === 'snow' && snowRockCount < maxSnowRocks) {
        const broadphaseR = computeRockBroadphaseHorizRadius(rocks.snowRockData.verts, sx, sz);
        if (isTooClose({ x: dir.x, y: dir.y, z: dir.z }, broadphaseR, 7.5)) continue;
        pos.copy(dir).multiplyScalar(groundR - 0.08 * sy - 1.0);
        quat.setFromUnitVectors(up, dir);
        spinQuat.setFromAxisAngle(dir, rand() * Math.PI * 2);
        quat.premultiply(spinQuat);
        rand();
        axX.set(1, 0, 0).applyQuaternion(quat).normalize();
        axY.set(0, 1, 0).applyQuaternion(quat).normalize();
        axZ.set(0, 0, 1).applyQuaternion(quat).normalize();
        const id = colliderId++;
        snowRockCount++;
        colliders.push({
          id,
          kind: 'rock',
          dir: { x: dir.x, y: dir.y, z: dir.z },
          groundR,
          radius: broadphaseR,
          height: sy,
          rockTransform: {
            basePos: { x: pos.x, y: pos.y, z: pos.z },
            axisX: { x: axX.x, y: axX.y, z: axX.z },
            axisY: { x: axY.x, y: axY.y, z: axY.z },
            axisZ: { x: axZ.x, y: axZ.y, z: axZ.z },
            scale: { x: sx, y: sy, z: sz },
            triangles: rocks.snowRockData.triangles,
          },
        });
        continue;
      } else if (domBiome === 'grass' && grassRockCount < maxGrassRocks) {
        const broadphaseR = computeRockBroadphaseHorizRadius(rocks.grassRockData.verts, sx, sz);
        if (isTooClose({ x: dir.x, y: dir.y, z: dir.z }, broadphaseR, 7.5)) continue;
        pos.copy(dir).multiplyScalar(groundR - 0.08 * sy - 1.0);
        quat.setFromUnitVectors(up, dir);
        spinQuat.setFromAxisAngle(dir, rand() * Math.PI * 2);
        quat.premultiply(spinQuat);
        rand();
        axX.set(1, 0, 0).applyQuaternion(quat).normalize();
        axY.set(0, 1, 0).applyQuaternion(quat).normalize();
        axZ.set(0, 0, 1).applyQuaternion(quat).normalize();
        const id = colliderId++;
        grassRockCount++;
        colliders.push({
          id,
          kind: 'rock',
          dir: { x: dir.x, y: dir.y, z: dir.z },
          groundR,
          radius: broadphaseR,
          height: sy,
          rockTransform: {
            basePos: { x: pos.x, y: pos.y, z: pos.z },
            axisX: { x: axX.x, y: axX.y, z: axX.z },
            axisY: { x: axY.x, y: axY.y, z: axY.z },
            axisZ: { x: axZ.x, y: axZ.y, z: axZ.z },
            scale: { x: sx, y: sy, z: sz },
            triangles: rocks.grassRockData.triangles,
          },
        });
        continue;
      }
    }

    if (slope > 22) continue;

    const treeHeight =
      attempt < 24
        ? 5.2 + rand() * 6.5
        : TREE_MIN_HEIGHT + Math.pow(rand(), 1.35) * (TREE_MAX_HEIGHT - TREE_MIN_HEIGHT);
    const xzScale = treeHeight * (0.85 + rand() * 0.3);

    quat.setFromUnitVectors(up, dir);
    spinQuat.setFromAxisAngle(dir, rand() * Math.PI * 2);
    quat.premultiply(spinQuat);

    if (domBiome === 'snow' && snowCount < maxSnowPines) {
      const trunkR = 0.048 * xzScale;
      if (isTooClose({ x: dir.x, y: dir.y, z: dir.z }, trunkR + treeHeight * 0.18, 6.0)) continue;
      rand();
      rand();
      const id = colliderId++;
      snowCount++;
      colliders.push({
        id,
        kind: 'tree',
        dir: { x: dir.x, y: dir.y, z: dir.z },
        groundR,
        radius: trunkR,
        height: treeHeight,
      });
    } else if (domBiome === 'desert' && cactiCount < maxCacti) {
      const trunkR = 0.056 * xzScale;
      if (isTooClose({ x: dir.x, y: dir.y, z: dir.z }, trunkR + treeHeight * 0.12, 6.0)) continue;
      rand();
      rand();
      const id = colliderId++;
      cactiCount++;
      colliders.push({
        id,
        kind: 'tree',
        dir: { x: dir.x, y: dir.y, z: dir.z },
        groundR,
        radius: trunkR,
        height: treeHeight,
      });
    } else if (domBiome === 'grass') {
      const speciesRoll = attempt < 40 ? attempt % 4 : Math.floor(rand() * 4);
      if (speciesRoll === 1 && birchCount < maxGrassBirch) {
        const trunkR = 0.044 * xzScale;
        if (isTooClose({ x: dir.x, y: dir.y, z: dir.z }, trunkR + treeHeight * 0.16, 6.0)) continue;
        rand();
        const id = colliderId++;
        birchCount++;
        colliders.push({
          id,
          kind: 'tree',
          dir: { x: dir.x, y: dir.y, z: dir.z },
          groundR,
          radius: trunkR,
          height: treeHeight,
        });
      } else if (speciesRoll === 2 && willowCount < maxGrassWillow) {
        const trunkR = 0.068 * xzScale;
        if (isTooClose({ x: dir.x, y: dir.y, z: dir.z }, trunkR + treeHeight * 0.2, 6.0)) continue;
        rand();
        const id = colliderId++;
        willowCount++;
        colliders.push({
          id,
          kind: 'tree',
          dir: { x: dir.x, y: dir.y, z: dir.z },
          groundR,
          radius: trunkR,
          height: treeHeight,
        });
      } else if (speciesRoll === 3 && cypressCount < maxGrassCypress) {
        const trunkR = 0.046 * xzScale;
        if (isTooClose({ x: dir.x, y: dir.y, z: dir.z }, trunkR + treeHeight * 0.12, 6.0)) continue;
        rand();
        const id = colliderId++;
        cypressCount++;
        colliders.push({
          id,
          kind: 'tree',
          dir: { x: dir.x, y: dir.y, z: dir.z },
          groundR,
          radius: trunkR,
          height: treeHeight,
        });
      } else if (oakCount < maxGrassOak) {
        const trunkR = 0.058 * xzScale;
        if (isTooClose({ x: dir.x, y: dir.y, z: dir.z }, trunkR + treeHeight * 0.2, 6.0)) continue;
        rand();
        rand();
        rand();
        const id = colliderId++;
        oakCount++;
        colliders.push({
          id,
          kind: 'tree',
          dir: { x: dir.x, y: dir.y, z: dir.z },
          groundR,
          radius: trunkR,
          height: treeHeight,
        });
      }
    }
  }

  // Plants (0.5 - 4.0u, alwaysSmashable)
  const plantAttempts = 3600;
  for (let pa = 0; pa < plantAttempts; pa++) {
    if (pa < 120) {
      const ang = (pa / 120) * Math.PI * 2 + (rand() - 0.5) * 0.3;
      const distAng = 0.025 + rand() * 0.2;
      const s = Math.sin(distAng);
      dir.set(Math.cos(ang) * s, Math.sin(ang) * s, Math.cos(distAng)).normalize();
    } else {
      const u = rand() * 2 - 1;
      const theta = rand() * Math.PI * 2;
      const s = Math.sqrt(1 - u * u);
      dir.set(Math.cos(theta) * s, u, Math.sin(theta) * s).normalize();
    }

    if (dir.z > 0.9992) continue;
    const elev = terrainHeightAt(dir.x, dir.y, dir.z);
    const slope = terrainSlopeDegAt(dir.x, dir.y, dir.z);
    if (slope > 26) continue;

    const biome = getBiomeWeights(dir.x, dir.y, dir.z, elev);
    const groundR = terrainRadiusAt(dir.x, dir.y, dir.z);
    const domOffset =
      biome.snow >= biome.grass && biome.snow >= biome.desert
        ? 5
        : biome.desert >= biome.grass && biome.desert >= biome.snow
          ? 10
          : 0;

    const localIdx = pa < 25 ? pa % 5 : Math.floor(rand() * 5);
    const modelIdx = domOffset + localIdx;
    const count = plantCounts[modelIdx];
    if (count >= maxPerPlantModel) continue;

    const plantH = PLANT_MIN_HEIGHT + rand() * (PLANT_MAX_HEIGHT - PLANT_MIN_HEIGHT);
    const plantXZ = plantH * (0.85 + rand() * 0.35);
    const colR = plantXZ * 0.36;

    if (isTooClose({ x: dir.x, y: dir.y, z: dir.z }, colR, 0.8)) continue;

    rand();
    rand();
    const id = colliderId++;
    plantCounts[modelIdx] = count + 1;
    colliders.push({
      id,
      kind: 'plant',
      dir: { x: dir.x, y: dir.y, z: dir.z },
      groundR,
      radius: colR,
      height: plantH,
      alwaysSmashable: true,
    });
  }

  rocks.grassRockGeo.dispose();
  rocks.snowRockGeo.dispose();
  rocks.desertRockGeo.dispose();
  return colliders;
}
