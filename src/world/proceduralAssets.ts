import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import {
  BALL_RADIUS_UNITS,
  ENERGY_ORB_COUNT,
  ENERGY_ORB_RADIUS,
  ORB_BEAM_HEIGHT,
  PLANET_BASE_RADIUS,
  PLANT_MAX_HEIGHT,
  PLANT_MIN_HEIGHT,
  ROCK_MAX_HEIGHT,
  ROCK_MIN_HEIGHT,
  TREE_MAX_HEIGHT,
  TREE_MIN_HEIGHT,
} from './constants';
import {
  createBarkTexture,
  createFoliageTexture,
  createHeroPlayerBallBumpTexture,
  createHeroPlayerBallTexture,
  createRockTexture,
} from './proceduralTextures';
import {
  computeOrbMinRespawnDist,
  getBiomeWeights,
  ObstacleCollider,
  SpatialColliderGrid,
  terrainHeightAt,
  terrainRadiusAt,
  terrainSlopeDegAt,
  Vec3,
} from './terrainMath';
import { createRockMeshesAndCollisionData } from './worldColliders';

function seededRandom(seed: number): () => number {
  let s = seed % 2147483647;
  if (s <= 0) s += 2147483646;
  return () => {
    s = (s * 16807) % 2147483647;
    return (s - 1) / 2147483646;
  };
}

/**
 * Normalizes a geometry into non-indexed BufferGeometry with position/normal/uv
 * so mergeGeometries never fails on mismatched index/attribute layouts.
 */
function prepPart(geo: THREE.BufferGeometry): THREE.BufferGeometry {
  const nonIndexed = geo.index ? geo.toNonIndexed() : geo.clone();
  if (!nonIndexed.attributes.normal) {
    nonIndexed.computeVertexNormals();
  }
  if (!nonIndexed.attributes.uv) {
    const count = nonIndexed.attributes.position.count;
    nonIndexed.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(count * 2), 2));
  }
  for (const key of Object.keys(nonIndexed.attributes)) {
    if (key !== 'position' && key !== 'normal' && key !== 'uv' && key !== 'color') {
      nonIndexed.deleteAttribute(key);
    }
  }
  return nonIndexed;
}

/**
 * Normalizes a geometry into non-indexed BufferGeometry with uniform vertex color baked in.
 */
function prepColoredPart(geo: THREE.BufferGeometry, hexColor: number): THREE.BufferGeometry {
  const g = prepPart(geo);
  const count = g.attributes.position.count;
  const c = new THREE.Color(hexColor);
  const colors = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    colors[i * 3 + 0] = c.r;
    colors[i * 3 + 1] = c.g;
    colors[i * 3 + 2] = c.b;
  }
  g.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  return g;
}

function displaceVertices(
  geo: THREE.BufferGeometry,
  amp: number,
  freq: number,
  seed: number,
): THREE.BufferGeometry {
  const pos = geo.attributes.position as THREE.BufferAttribute;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    const n =
      Math.sin(x * freq + seed) *
      Math.cos(y * (freq * 1.17) + seed * 1.3) *
      Math.sin(z * (freq * 0.91) - seed * 0.7);
    const s = 1 + n * amp;
    pos.setXYZ(i, x * s, y * s, z * s);
  }
  geo.computeVertexNormals();
  return geo;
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

/**
 * Builds the hero rolling sphere: strictly smooth 100% round sphere
 * wrapped in 512x512 Planet Earth albedo + topographic bump textures.
 */
export function createRollingBallGroup(
  maxAnisotropy: number,
  enableShadows: boolean,
): { group: THREE.Group; dispose: () => void } {
  const group = new THREE.Group();
  const r = BALL_RADIUS_UNITS;

  const aniso = Math.max(1, Math.min(1, maxAnisotropy));
  const heroTex = createHeroPlayerBallTexture(aniso);
  const heroBump = createHeroPlayerBallBumpTexture(aniso);

  const sphereGeo = new THREE.SphereGeometry(r, 40, 30);
  const sphereMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: heroTex,
    bumpMap: heroBump,
    bumpScale: 0.08,
    roughness: 0.56,
    metalness: 0.04,
    envMapIntensity: 0.10,
  });

  const ballMesh = new THREE.Mesh(sphereGeo, sphereMat);
  ballMesh.castShadow = enableShadows;
  ballMesh.receiveShadow = enableShadows;
  group.add(ballMesh);

  return {
    group,
    dispose: () => {
      heroTex.dispose();
      heroBump.dispose();
      sphereGeo.dispose();
      sphereMat.dispose();
    },
  };
}

/** Builds 5 distinct normalized (height = 1.0) vertex-colored small plants for a biome */
function buildGrassPlantGeometries(): THREE.BufferGeometry[] {
  // 1. Wildflower Clump (multi-stem flowers with colorful petals)
  const p1Parts: THREE.BufferGeometry[] = [];
  const flowerCols = [0xd6ae18, 0xd15d98, 0x329fd1, 0xd67b32, 0xc264d1];
  for (let i = 0; i < 5; i++) {
    const ang = (i / 5) * Math.PI * 2 + 0.2;
    const tilt = 0.22 + (i % 2) * 0.14;
    const h = 0.65 + (i % 3) * 0.14;
    const stem = new THREE.CylinderGeometry(0.025, 0.036, h, 5);
    stem.translate(0, h * 0.5, 0);
    stem.rotateZ(tilt);
    stem.rotateY(ang);
    p1Parts.push(prepColoredPart(stem, 0x3f8f29));
    stem.dispose();

    const tipX = Math.sin(tilt) * h * Math.cos(ang);
    const tipY = Math.cos(tilt) * h;
    const tipZ = -Math.sin(tilt) * h * Math.sin(ang);
    const bud = new THREE.DodecahedronGeometry(0.14, 0);
    bud.translate(tipX, tipY, tipZ);
    p1Parts.push(prepColoredPart(bud, flowerCols[i]));
    bud.dispose();
  }
  const p1 = normalizeHeightToUnit(mergeGeometries(p1Parts));
  p1Parts.forEach((g) => g.dispose());

  // 2. Woodland Fern Rosette (arching radial frond blades)
  const p2Parts: THREE.BufferGeometry[] = [];
  for (let i = 0; i < 7; i++) {
    const ang = (i / 7) * Math.PI * 2;
    const frond = new THREE.ConeGeometry(0.14, 0.92, 4);
    frond.scale(1.2, 1.0, 0.28);
    frond.translate(0, 0.46, 0);
    frond.rotateX(0.68 + (i % 2) * 0.16);
    frond.rotateY(ang);
    p2Parts.push(prepColoredPart(frond, i % 2 === 0 ? 0x2f7d32 : 0x4ca644));
    frond.dispose();
  }
  const p2 = normalizeHeightToUnit(mergeGeometries(p2Parts));
  p2Parts.forEach((g) => g.dispose());

  // 3. Lush Berry Bush (lobed leafy mounds dotted with red berries)
  const p3Parts: THREE.BufferGeometry[] = [];
  const bushNodes: [number, number, number, number][] = [
    [0, 0.42, 0, 0.42],
    [0.24, 0.3, 0.12, 0.28],
    [-0.22, 0.34, 0.16, 0.27],
    [0.05, 0.32, -0.24, 0.28],
  ];
  for (const [bx, by, bz, br] of bushNodes) {
    const m = displaceVertices(new THREE.IcosahedronGeometry(br, 1), 0.12, 8, bx * 7);
    m.translate(bx, by, bz);
    p3Parts.push(prepColoredPart(m, 0x2e6f2c));
    m.dispose();
  }
  for (let b = 0; b < 7; b++) {
    const ang = (b / 7) * Math.PI * 2;
    const berry = new THREE.SphereGeometry(0.068, 6, 5);
    berry.translate(Math.cos(ang) * 0.34, 0.38 + (b % 3) * 0.14, Math.sin(ang) * 0.34);
    p3Parts.push(prepColoredPart(berry, b % 2 === 0 ? 0xdc2626 : 0xf59e0b));
    berry.dispose();
  }
  const p3 = normalizeHeightToUnit(mergeGeometries(p3Parts));
  p3Parts.forEach((g) => g.dispose());

  // 4. Tall Meadow Cattails / Reeds (vertical slender stalks + brown seed heads)
  const p4Parts: THREE.BufferGeometry[] = [];
  for (let i = 0; i < 6; i++) {
    const ang = (i / 6) * Math.PI * 2;
    const ox = Math.cos(ang) * 0.14;
    const oz = Math.sin(ang) * 0.14;
    const h = 0.72 + (i % 3) * 0.13;
    const stalk = new THREE.CylinderGeometry(0.018, 0.028, h, 5);
    stalk.translate(ox, h * 0.5, oz);
    p4Parts.push(prepColoredPart(stalk, 0x4d7c2b));
    stalk.dispose();

    if (i % 2 === 0) {
      const head = new THREE.CylinderGeometry(0.048, 0.048, 0.18, 6);
      head.translate(ox, h - 0.12, oz);
      p4Parts.push(prepColoredPart(head, 0x6b3e1b));
      head.dispose();
    }
  }
  const p4 = normalizeHeightToUnit(mergeGeometries(p4Parts));
  p4Parts.forEach((g) => g.dispose());

  // 5. Forest Mushroom Cluster (3 curved ivory stalks + vibrant orange-red domed caps)
  const p5Parts: THREE.BufferGeometry[] = [];
  const mushSpecs: [number, number, number, number][] = [
    [0, 0.82, 0.32, 0],
    [0.24, 0.56, 0.22, 0.18],
    [-0.22, 0.48, 0.19, -0.16],
  ];
  for (const [mx, mh, cr, mz] of mushSpecs) {
    const st = new THREE.CylinderGeometry(0.055, 0.075, mh * 0.78, 7);
    st.translate(mx, mh * 0.39, mz);
    p5Parts.push(prepColoredPart(st, 0xcbc0ae));
    st.dispose();

    const cap = new THREE.ConeGeometry(cr, mh * 0.28, 9);
    cap.translate(mx, mh * 0.84, mz);
    p5Parts.push(prepColoredPart(cap, 0xd94826));
    cap.dispose();
  }
  const p5 = normalizeHeightToUnit(mergeGeometries(p5Parts));
  p5Parts.forEach((g) => g.dispose());

  return [p1, p2, p3, p4, p5];
}

function buildSnowPlantGeometries(): THREE.BufferGeometry[] {
  // 1. Frosted Dwarf Juniper (twisted woody twigs + frost-dusted blue-green pads)
  const p1Parts: THREE.BufferGeometry[] = [];
  const trunk = new THREE.CylinderGeometry(0.04, 0.07, 0.48, 6);
  trunk.translate(0, 0.24, 0);
  p1Parts.push(prepColoredPart(trunk, 0x5c4637));
  trunk.dispose();
  const puffs: [number, number, number, number, number][] = [
    [0, 0.58, 0, 0.32, 0x3b6e6c],
    [0.2, 0.46, 0.1, 0.22, 0x4c8582],
    [-0.18, 0.5, -0.1, 0.22, 0xb4cde0],
  ];
  for (const [x, y, z, r, col] of puffs) {
    const g = displaceVertices(new THREE.IcosahedronGeometry(r, 1), 0.14, 9, x * 5);
    g.translate(x, y, z);
    p1Parts.push(prepColoredPart(g, col));
    g.dispose();
  }
  const p1 = normalizeHeightToUnit(mergeGeometries(p1Parts));
  p1Parts.forEach((g) => g.dispose());

  // 2. Alpine Cushion Moss & Ice Lichen (frosted mossy hummock domes)
  const p2Parts: THREE.BufferGeometry[] = [];
  const mounds: [number, number, number, number, number][] = [
    [0, 0.28, 0, 0.45, 0x5c7c66],
    [0.26, 0.22, 0.14, 0.28, 0x7a9a86],
    [-0.24, 0.24, -0.12, 0.3, 0xa8c3d6],
  ];
  for (const [x, y, z, r, col] of mounds) {
    const m = new THREE.SphereGeometry(r, 8, 6);
    m.scale(1.15, 0.62, 1.15);
    m.translate(x, y, z);
    p2Parts.push(prepColoredPart(m, col));
    m.dispose();
  }
  const p2 = normalizeHeightToUnit(mergeGeometries(p2Parts));
  p2Parts.forEach((g) => g.dispose());

  // 3. Snowdrop Ice-Flower Stalks (arched pale stems + icy white bell blooms)
  const p3Parts: THREE.BufferGeometry[] = [];
  for (let i = 0; i < 4; i++) {
    const ang = (i / 4) * Math.PI * 2 + 0.4;
    const h = 0.72 + (i % 2) * 0.15;
    const st = new THREE.CylinderGeometry(0.022, 0.03, h, 5);
    st.translate(0, h * 0.5, 0);
    st.rotateZ(0.28);
    st.rotateY(ang);
    p3Parts.push(prepColoredPart(st, 0x4f7d6e));
    st.dispose();

    const bell = new THREE.ConeGeometry(0.11, 0.18, 6);
    bell.rotateX(Math.PI);
    bell.translate(Math.sin(0.28) * h * Math.cos(ang), Math.cos(0.28) * h, -Math.sin(0.28) * h * Math.sin(ang));
    p3Parts.push(prepColoredPart(bell, 0xc2d3e0));
    bell.dispose();
  }
  const p3 = normalizeHeightToUnit(mergeGeometries(p3Parts));
  p3Parts.forEach((g) => g.dispose());

  // 4. Glacial Frost Briars / Silver Ice-Fern (crystalline frosted blades)
  const p4Parts: THREE.BufferGeometry[] = [];
  for (let i = 0; i < 6; i++) {
    const ang = (i / 6) * Math.PI * 2;
    const spike = new THREE.ConeGeometry(0.11, 0.88, 4);
    spike.translate(0, 0.44, 0);
    spike.rotateX(0.42 + (i % 2) * 0.18);
    spike.rotateY(ang);
    p4Parts.push(prepColoredPart(spike, i % 2 === 0 ? 0x7aa9d9 : 0xa6b3c2));
    spike.dispose();
  }
  const p4 = normalizeHeightToUnit(mergeGeometries(p4Parts));
  p4Parts.forEach((g) => g.dispose());

  // 5. Dwarf Tundra Willow (forked winter twigs holding snow puffs)
  const p5Parts: THREE.BufferGeometry[] = [];
  for (let i = 0; i < 4; i++) {
    const ang = (i / 4) * Math.PI * 2;
    const br = new THREE.CylinderGeometry(0.024, 0.042, 0.68, 5);
    br.translate(0, 0.34, 0);
    br.rotateZ(0.38);
    br.rotateY(ang);
    p5Parts.push(prepColoredPart(br, 0x4a3b32));
    br.dispose();

    const snowCap = new THREE.IcosahedronGeometry(0.14, 0);
    snowCap.translate(Math.sin(0.38) * 0.64 * Math.cos(ang), Math.cos(0.38) * 0.64, -Math.sin(0.38) * 0.64 * Math.sin(ang));
    p5Parts.push(prepColoredPart(snowCap, 0xc0d1de));
    snowCap.dispose();
  }
  const p5 = normalizeHeightToUnit(mergeGeometries(p5Parts));
  p5Parts.forEach((g) => g.dispose());

  return [p1, p2, p3, p4, p5];
}

function buildDesertPlantGeometries(): THREE.BufferGeometry[] {
  // 1. Agave / Aloe Succulent Rosette (thick pointed leaves radiating out)
  const p1Parts: THREE.BufferGeometry[] = [];
  for (let i = 0; i < 8; i++) {
    const ang = (i / 8) * Math.PI * 2;
    const tier = i % 2;
    const blade = new THREE.ConeGeometry(0.11, 0.78 - tier * 0.16, 4);
    blade.scale(1.1, 1.0, 0.45);
    blade.translate(0, (0.78 - tier * 0.16) * 0.5, 0);
    blade.rotateX(0.55 + tier * 0.35);
    blade.rotateY(ang);
    p1Parts.push(prepColoredPart(blade, tier === 0 ? 0x4d8b55 : 0x67a66a));
    blade.dispose();
  }
  const p1 = normalizeHeightToUnit(mergeGeometries(p1Parts));
  p1Parts.forEach((g) => g.dispose());

  // 2. Prickly Pear Pad Cactus (flattened branching paddles + coral blossom)
  const p2Parts: THREE.BufferGeometry[] = [];
  const pads: [number, number, number, number, number][] = [
    [0, 0.25, 0, 0, 0.24],
    [0.18, 0.56, 0.04, 0.35, 0.21],
    [-0.18, 0.52, -0.05, -0.4, 0.2],
  ];
  for (const [px, py, pz, rz, pr] of pads) {
    const pad = new THREE.SphereGeometry(pr, 8, 6);
    pad.scale(0.92, 1.28, 0.34);
    pad.rotateZ(rz);
    pad.translate(px, py, pz);
    p2Parts.push(prepColoredPart(pad, 0x3b8744));
    pad.dispose();
  }
  const bloom = new THREE.DodecahedronGeometry(0.085, 0);
  bloom.translate(0.19, 0.84, 0.04);
  p2Parts.push(prepColoredPart(bloom, 0xf43f5e));
  bloom.dispose();
  const p2 = normalizeHeightToUnit(mergeGeometries(p2Parts));
  p2Parts.forEach((g) => g.dispose());

  // 3. Barrel Cactus (ribbed squat cactus sphere + golden-pink crown flower)
  const p3Parts: THREE.BufferGeometry[] = [];
  const body = new THREE.SphereGeometry(0.42, 10, 7);
  body.scale(1.0, 0.92, 1.0);
  body.translate(0, 0.38, 0);
  p3Parts.push(prepColoredPart(body, 0x4b8f3c));
  body.dispose();
  const crown = new THREE.ConeGeometry(0.14, 0.16, 7);
  crown.rotateX(Math.PI);
  crown.translate(0, 0.82, 0);
  p3Parts.push(prepColoredPart(crown, 0xdba31c));
  crown.dispose();
  const p3 = normalizeHeightToUnit(mergeGeometries(p3Parts));
  p3Parts.forEach((g) => g.dispose());

  // 4. Desert Sagebrush / Tumbleweed Scrub (dry tangled dusty-olive shrub)
  const p4Parts: THREE.BufferGeometry[] = [];
  for (let i = 0; i < 5; i++) {
    const ang = (i / 5) * Math.PI * 2;
    const tuft = displaceVertices(new THREE.IcosahedronGeometry(0.24, 0), 0.22, 11, i * 2.1);
    tuft.translate(Math.cos(ang) * 0.18, 0.34 + (i % 2) * 0.14, Math.sin(ang) * 0.18);
    p4Parts.push(prepColoredPart(tuft, i % 2 === 0 ? 0x8f8356 : 0x76784f));
    tuft.dispose();
  }
  const p4 = normalizeHeightToUnit(mergeGeometries(p4Parts));
  p4Parts.forEach((g) => g.dispose());

  // 5. Desert Yucca Tuft (stubby woody base + spiky sword crown)
  const p5Parts: THREE.BufferGeometry[] = [];
  const base = new THREE.CylinderGeometry(0.1, 0.13, 0.36, 7);
  base.translate(0, 0.18, 0);
  p5Parts.push(prepColoredPart(base, 0x735338));
  base.dispose();
  for (let i = 0; i < 9; i++) {
    const ang = (i / 9) * Math.PI * 2;
    const sword = new THREE.ConeGeometry(0.055, 0.65, 4);
    sword.translate(0, 0.32, 0);
    sword.rotateX(0.45 + (i % 3) * 0.22);
    sword.rotateY(ang);
    sword.translate(0, 0.34, 0);
    p5Parts.push(prepColoredPart(sword, 0x5c8c46));
    sword.dispose();
  }
  const p5 = normalizeHeightToUnit(mergeGeometries(p5Parts));
  p5Parts.forEach((g) => g.dispose());

  return [p1, p2, p3, p4, p5];
}

type PropBucketKind =
  | 'grass_oak'
  | 'grass_birch'
  | 'grass_willow'
  | 'grass_cypress'
  | 'snow_pine'
  | 'cactus'
  | 'rock_grass'
  | 'rock_snow'
  | 'rock_desert'
  | 'plant';

interface ObstacleInstanceRef {
  kind: PropBucketKind;
  plantModelIdx?: number;
  index: number;
  baseColor: THREE.Color;
}

interface SmashSplinter {
  active: boolean;
  age: number;
  life: number;
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  rotAxis: THREE.Vector3;
  spin: number;
  scale: number;
}

const MAX_SMASH_SPLINTERS = 112;

export function computePropNightScale(sunElev: number, minNightScale = 0.44): number {
  const clampedMin = Math.max(0.1, Math.min(1.0, minNightScale));
  const t = Math.max(0, Math.min(1, (sunElev - -0.22) / (0.14 - -0.22)));
  const smooth = t * t * (3 - 2 * t);
  return clampedMin + (1 - clampedMin) * smooth;
}

function attachNightLightBalance(
  mat: THREE.MeshStandardMaterial,
  sunDirUniform: { value: THREE.Vector3 },
  minNightScale: number,
  cacheKeySuffix: string,
): void {
  mat.customProgramCacheKey = () => `prop-night-balance-${cacheKeySuffix}`;
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uPropSunDir = sunDirUniform;
    shader.uniforms.uPropMinNightScale = { value: minNightScale };

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
         varying vec3 vPropWorldPos;`,
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
         vec4 propWp = vec4(transformed, 1.0);
         #ifdef USE_INSTANCING
           propWp = instanceMatrix * propWp;
         #endif
         propWp = modelMatrix * propWp;
         vPropWorldPos = propWp.xyz;`,
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
         uniform vec3 uPropSunDir;
         uniform float uPropMinNightScale;
         varying vec3 vPropWorldPos;`,
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
         float propSunElev = dot(normalize(vPropWorldPos), normalize(uPropSunDir));
         float propDayBlend = smoothstep(-0.22, 0.14, propSunElev);
         diffuseColor.rgb *= mix(uPropMinNightScale, 1.0, propDayBlend);`,
      );
  };
  mat.needsUpdate = true;
}

interface PropBucket {
  kind: PropBucketKind;
  plantModelIdx?: number;
  capacity: number;
  count: number;
  isSmallPlant: boolean;
  primaryMesh: THREE.InstancedMesh;
  secondaryMesh?: THREE.InstancedMesh;
  coloredMesh?: THREE.InstancedMesh;
  dirs: Float32Array;
  matrices: Float32Array;
  colors: Float32Array;
  smashed: Uint8Array;
  visSlot: Int32Array;
}

export interface BiomePropsBundle {
  group: THREE.Group;
  colliders: ObstacleCollider[];
  smashObstacleByColliderId: (colliderId: number, impactDir: Vec3) => void;
  restoreAllObstacles: () => void;
  setShadowTier: (plantsCast: boolean, propsCast: boolean) => void;
  setStaticMatricesEnabled: (enabled: boolean) => void;
  markShadowMaterialsDirty: () => void;
  setSunDirection: (dir: Vec3) => void;
  updateVisibility: (camUnitDir: Vec3, camDistFromCenter: number, playerBallRadius: number) => void;
  getVisibleCount: () => number;
  stepEffects: (dt: number) => void;
  dispose: () => void;
}

/**
 * Populates the 2000x2000 spherical world with:
 * - 4 Grass tree species (Oak + Silver Birch + Weeping Willow + Tall Cypress), Snow Pines, Desert Cacti (5–50u)
 * - 3 Biome-specific sculpted rock models (Mossy Boulder / Alpine Crag / Sandstone Mesa) with 0-margin polyhedral collision
 * - 15 distinct biome-specific small plants (5 per biome, 0.5–4.0u, ALWAYS smashable on contact)
 */
export function createBiomeProps(
  maxAnisotropy = 1,
  enableShadows = true,
): BiomePropsBundle {
  const group = new THREE.Group();
  const colliders: ObstacleCollider[] = [];
  const obstacleLookup = new Map<number, ObstacleInstanceRef>();
  const rand = seededRandom(8421);

  const aniso = Math.max(1, Math.min(1, maxAnisotropy));
  const barkTex = createBarkTexture(aniso);
  const foliageTex = createFoliageTexture(aniso);
  const rockTex = createRockTexture(aniso);
  const propSunDirUniform = {
    value: new THREE.Vector3(0.76, -0.24, 0.60).normalize(),
  };

  const maxGrassOak = 240;
  const maxGrassBirch = 150;
  const maxGrassWillow = 130;
  const maxGrassCypress = 150;
  const maxSnowPines = 280;
  const maxCacti = 220;

  const maxGrassRocks = 180;
  const maxSnowRocks = 140;
  const maxDesertRocks = 140;

  const maxPerPlantModel = 120; // 15 plant models x 120 = up to 1,800 smashable biome plants

  // --- 1A. Grassland Oak Tree (Trunk norm radius = 0.058) ---
  const grassTrunkParts: THREE.BufferGeometry[] = [];
  const rootFlare = new THREE.CylinderGeometry(0.056, 0.092, 0.14, 9);
  rootFlare.translate(0, 0.07, 0);
  grassTrunkParts.push(prepPart(rootFlare));
  rootFlare.dispose();

  const mainTrunk = new THREE.CylinderGeometry(0.036, 0.058, 0.56, 9);
  mainTrunk.translate(0, 0.34, 0);
  grassTrunkParts.push(prepPart(mainTrunk));
  mainTrunk.dispose();

  const branchConfigs: [number, number, number, number][] = [
    [0.0, 0.52, 0.12, 0.34],
    [2.1, 0.46, 0.14, 0.32],
    [4.2, 0.5, 0.13, 0.3],
  ];
  for (const [yaw, startY, tiltDist, len] of branchConfigs) {
    const br = new THREE.CylinderGeometry(0.016, 0.03, len, 7);
    br.translate(0, len * 0.5, 0);
    br.rotateZ(-0.62);
    br.rotateY(yaw);
    br.translate(Math.cos(yaw) * tiltDist * 0.18, startY, -Math.sin(yaw) * tiltDist * 0.18);
    grassTrunkParts.push(prepPart(br));
    br.dispose();
  }
  const grassTrunkGeo = mergeGeometries(grassTrunkParts);
  grassTrunkParts.forEach((g) => g.dispose());

  const grassTrunkMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: barkTex,
    roughness: 0.92,
    metalness: 0.02,
    envMapIntensity: 0.08,
  });

  const grassCrownParts: THREE.BufferGeometry[] = [];
  const canopyClusters: [number, number, number, number, number][] = [
    [0, 0.78, 0, 0.24, 1.1],
    [0.14, 0.67, 0.08, 0.19, 2.3],
    [-0.14, 0.69, 0.06, 0.18, 3.7],
    [0.03, 0.65, -0.15, 0.19, 4.9],
    [-0.08, 0.85, -0.04, 0.17, 6.2],
    [0.1, 0.82, 0.04, 0.15, 7.5],
  ];
  for (const [cx, cy, cz, cr, seed] of canopyClusters) {
    const cl = displaceVertices(new THREE.IcosahedronGeometry(cr, 1), 0.14, 12.0, seed);
    cl.translate(cx, cy, cz);
    grassCrownParts.push(prepPart(cl));
    cl.dispose();
  }
  const grassCrownGeo = mergeGeometries(grassCrownParts);
  grassCrownParts.forEach((g) => g.dispose());

  const grassCrownMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: foliageTex,
    roughness: 0.84,
    metalness: 0.02,
    envMapIntensity: 0.08,
  });
  attachNightLightBalance(grassCrownMat, propSunDirUniform, 0.66, 'grass-crown');

  const grassTrunks = new THREE.InstancedMesh(grassTrunkGeo, grassTrunkMat, maxGrassOak);
  const grassCrowns = new THREE.InstancedMesh(grassCrownGeo, grassCrownMat, maxGrassOak);
  grassTrunks.castShadow = enableShadows;
  grassTrunks.receiveShadow = enableShadows;
  grassCrowns.castShadow = enableShadows;
  grassCrowns.receiveShadow = enableShadows;

  // --- Shared Vertex-Colored Material for the 3 Additional Grass Trees & 15 Plants ---
  const vertexColoredMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    vertexColors: true,
    roughness: 0.86,
    metalness: 0.02,
    envMapIntensity: 0.08,
  });
  attachNightLightBalance(vertexColoredMat, propSunDirUniform, 0.68, 'vertex-colored');

  // --- 1B. Grass Tree #2: Silver Birch (pale white trunk + airy light-emerald canopy, trunk normR = 0.044) ---
  const birchParts: THREE.BufferGeometry[] = [];
  const bStem = new THREE.CylinderGeometry(0.024, 0.044, 0.72, 8);
  bStem.translate(0, 0.36, 0);
  birchParts.push(prepColoredPart(bStem, 0x9c9a92));
  bStem.dispose();
  for (let b = 0; b < 3; b++) {
    const yaw = (b / 3) * Math.PI * 2 + 0.4;
    const br = new THREE.CylinderGeometry(0.012, 0.02, 0.28, 6);
    br.translate(0, 0.14, 0);
    br.rotateZ(-0.48);
    br.rotateY(yaw);
    br.translate(0, 0.56, 0);
    birchParts.push(prepColoredPart(br, 0x94918a));
    br.dispose();
  }
  const birchCrowns: [number, number, number, number][] = [
    [0, 0.86, 0, 0.19],
    [0.12, 0.76, 0.06, 0.14],
    [-0.11, 0.78, -0.05, 0.14],
    [0.02, 0.72, 0.11, 0.13],
  ];
  for (const [cx, cy, cz, cr] of birchCrowns) {
    const c = displaceVertices(new THREE.IcosahedronGeometry(cr, 1), 0.14, 13, cx * 9);
    c.translate(cx, cy, cz);
    birchParts.push(prepColoredPart(c, 0x59a33e));
    c.dispose();
  }
  const birchGeo = normalizeHeightToUnit(mergeGeometries(birchParts));
  birchParts.forEach((g) => g.dispose());
  const grassBirches = new THREE.InstancedMesh(birchGeo, vertexColoredMat, maxGrassBirch);
  grassBirches.castShadow = enableShadows;
  grassBirches.receiveShadow = enableShadows;

  // --- 1C. Grass Tree #3: Weeping Willow (broad gnarled trunk + drooping cascading green curtains, trunk normR = 0.068) ---
  const willowParts: THREE.BufferGeometry[] = [];
  const wStem = new THREE.CylinderGeometry(0.044, 0.068, 0.54, 9);
  wStem.translate(0, 0.27, 0);
  willowParts.push(prepColoredPart(wStem, 0x57402b));
  wStem.dispose();
  const wTop = displaceVertices(new THREE.IcosahedronGeometry(0.26, 1), 0.1, 8, 1.7);
  wTop.scale(1.25, 0.78, 1.25);
  wTop.translate(0, 0.74, 0);
  willowParts.push(prepColoredPart(wTop, 0x4b943a));
  wTop.dispose();
  for (let i = 0; i < 8; i++) {
    const ang = (i / 8) * Math.PI * 2;
    const curtain = new THREE.CylinderGeometry(0.065, 0.032, 0.48, 6);
    curtain.translate(Math.cos(ang) * 0.24, 0.52, Math.sin(ang) * 0.24);
    willowParts.push(prepColoredPart(curtain, i % 2 === 0 ? 0x5ca642 : 0x6bb54b));
    curtain.dispose();
  }
  const willowGeo = normalizeHeightToUnit(mergeGeometries(willowParts));
  willowParts.forEach((g) => g.dispose());
  const grassWillows = new THREE.InstancedMesh(willowGeo, vertexColoredMat, maxGrassWillow);
  grassWillows.castShadow = enableShadows;
  grassWillows.receiveShadow = enableShadows;

  // --- 1D. Grass Tree #4: Tall Mediterranean Cypress (slender flame-shaped dark conifer spire, trunk normR = 0.046) ---
  const cypressParts: THREE.BufferGeometry[] = [];
  const cStem = new THREE.CylinderGeometry(0.028, 0.046, 0.28, 8);
  cStem.translate(0, 0.14, 0);
  cypressParts.push(prepColoredPart(cStem, 0x4d3626));
  cStem.dispose();
  const cLower = new THREE.ConeGeometry(0.14, 0.58, 9);
  displaceVertices(cLower, 0.07, 16, 2.2);
  cLower.translate(0, 0.52, 0);
  cypressParts.push(prepColoredPart(cLower, 0x1f592c));
  cLower.dispose();
  const cUpper = new THREE.ConeGeometry(0.11, 0.48, 9);
  displaceVertices(cUpper, 0.07, 18, 4.1);
  cUpper.translate(0, 0.76, 0);
  cypressParts.push(prepColoredPart(cUpper, 0x266b34));
  cUpper.dispose();
  const cypressGeo = normalizeHeightToUnit(mergeGeometries(cypressParts));
  cypressParts.forEach((g) => g.dispose());
  const grassCypresses = new THREE.InstancedMesh(cypressGeo, vertexColoredMat, maxGrassCypress);
  grassCypresses.castShadow = enableShadows;
  grassCypresses.receiveShadow = enableShadows;

  // --- 2. Alpine Snow Conifer ---
  const snowTrunkParts: THREE.BufferGeometry[] = [];
  const sRoot = new THREE.CylinderGeometry(0.044, 0.078, 0.12, 8);
  sRoot.translate(0, 0.06, 0);
  snowTrunkParts.push(prepPart(sRoot));
  sRoot.dispose();
  const sStem = new THREE.CylinderGeometry(0.024, 0.048, 0.54, 8);
  sStem.translate(0, 0.32, 0);
  snowTrunkParts.push(prepPart(sStem));
  sStem.dispose();
  const snowTrunkGeo = mergeGeometries(snowTrunkParts);
  snowTrunkParts.forEach((g) => g.dispose());

  const snowTrunkMat = new THREE.MeshStandardMaterial({
    color: 0x6b5244,
    map: barkTex,
    roughness: 0.92,
    envMapIntensity: 0.08,
  });

  const snowCrownParts: THREE.BufferGeometry[] = [];
  const pineTiers: [number, number, number][] = [
    [0.32, 0.3, 0.25],
    [0.5, 0.29, 0.2],
    [0.68, 0.27, 0.15],
    [0.86, 0.28, 0.1],
  ];
  for (let t = 0; t < pineTiers.length; t++) {
    const [cy, ch, cr] = pineTiers[t];
    const cone = new THREE.ConeGeometry(cr, ch, 10);
    displaceVertices(cone, 0.09, 18.0, 2.0 + t * 1.9);
    cone.translate(0, cy, 0);
    snowCrownParts.push(prepPart(cone));
    cone.dispose();
  }
  const snowCrownGeo = mergeGeometries(snowCrownParts);
  snowCrownParts.forEach((g) => g.dispose());

  const snowCrownMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: foliageTex,
    roughness: 0.8,
    metalness: 0.03,
    envMapIntensity: 0.08,
  });
  attachNightLightBalance(snowCrownMat, propSunDirUniform, 0.70, 'snow-crown');
  const snowTrunks = new THREE.InstancedMesh(snowTrunkGeo, snowTrunkMat, maxSnowPines);
  const snowCrowns = new THREE.InstancedMesh(snowCrownGeo, snowCrownMat, maxSnowPines);
  snowTrunks.castShadow = enableShadows;
  snowCrowns.castShadow = enableShadows;
  snowCrowns.receiveShadow = enableShadows;

  // --- 3. Sculpted Desert Saguaro Cactus ---
  const cactusParts: THREE.BufferGeometry[] = [];
  const mainStem = new THREE.CylinderGeometry(0.048, 0.056, 0.94, 10);
  mainStem.translate(0, 0.47, 0);
  cactusParts.push(prepPart(mainStem));
  mainStem.dispose();
  const stemCap = new THREE.SphereGeometry(0.048, 10, 6);
  stemCap.translate(0, 0.94, 0);
  cactusParts.push(prepPart(stemCap));
  stemCap.dispose();
  const armSpecs: [number, number, number][] = [
    [1, 0.42, 0.26],
    [-1, 0.54, 0.22],
  ];
  for (const [side, baseY, upLen] of armSpecs) {
    const horiz = new THREE.CylinderGeometry(0.032, 0.034, 0.14, 8);
    horiz.rotateZ(Math.PI / 2);
    horiz.translate(side * 0.09, baseY, 0);
    cactusParts.push(prepPart(horiz));
    horiz.dispose();
    const elbow = new THREE.SphereGeometry(0.034, 8, 6);
    elbow.translate(side * 0.15, baseY, 0);
    cactusParts.push(prepPart(elbow));
    elbow.dispose();
    const vert = new THREE.CylinderGeometry(0.03, 0.033, upLen, 8);
    vert.translate(side * 0.15, baseY + upLen * 0.5, 0);
    cactusParts.push(prepPart(vert));
    vert.dispose();
    const tip = new THREE.SphereGeometry(0.03, 8, 6);
    tip.translate(side * 0.15, baseY + upLen, 0);
    cactusParts.push(prepPart(tip));
    tip.dispose();
  }
  const cactusGeo = mergeGeometries(cactusParts);
  cactusParts.forEach((g) => g.dispose());

  const cactusMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.84,
    metalness: 0.02,
    envMapIntensity: 0.08,
  });
  attachNightLightBalance(cactusMat, propSunDirUniform, 0.64, 'cactus');
  const cactiMesh = new THREE.InstancedMesh(cactusGeo, cactusMat, maxCacti);
  cactiMesh.castShadow = enableShadows;
  cactiMesh.receiveShadow = enableShadows;

  // --- 4. 3 Biome-Specific Sculpted Rock Geometries ---
  const rockMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: rockTex,
    roughness: 0.9,
    metalness: 0.04,
    envMapIntensity: 0.08,
  });

  const {
    grassRockGeo,
    snowRockGeo,
    desertRockGeo,
    grassRockData,
    snowRockData,
    desertRockData,
  } = createRockMeshesAndCollisionData();

  const grassRocksMesh = new THREE.InstancedMesh(grassRockGeo, rockMat, maxGrassRocks);
  grassRocksMesh.castShadow = enableShadows;
  grassRocksMesh.receiveShadow = enableShadows;

  const snowRocksMesh = new THREE.InstancedMesh(snowRockGeo, rockMat, maxSnowRocks);
  snowRocksMesh.castShadow = enableShadows;
  snowRocksMesh.receiveShadow = enableShadows;

  const desertRocksMesh = new THREE.InstancedMesh(desertRockGeo, rockMat, maxDesertRocks);
  desertRocksMesh.castShadow = enableShadows;
  desertRocksMesh.receiveShadow = enableShadows;

  // --- 5. 15 Distinct Small Biome Plants (5 Grass, 5 Snow, 5 Desert; 0.5-4.0u, ALWAYS smashable) ---
  const grassPlantGeos = buildGrassPlantGeometries();
  const snowPlantGeos = buildSnowPlantGeometries();
  const desertPlantGeos = buildDesertPlantGeometries();
  const allPlantGeos = [...grassPlantGeos, ...snowPlantGeos, ...desertPlantGeos]; // indices 0..4 grass, 5..9 snow, 10..14 desert
  const plantMeshes = allPlantGeos.map((geo) => {
    const m = new THREE.InstancedMesh(geo, vertexColoredMat, maxPerPlantModel);
    m.castShadow = enableShadows;
    m.receiveShadow = enableShadows;
    return m;
  });
  const plantCounts = new Array<number>(allPlantGeos.length).fill(0);

  // --- 6. Smash Splinters / Petals Pool ---
  const splinterGeo = new THREE.BoxGeometry(0.45, 0.28, 1.15);
  const splinterMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.88,
    envMapIntensity: 0.08,
  });
  const splinterMesh = new THREE.InstancedMesh(splinterGeo, splinterMat, MAX_SMASH_SPLINTERS);
  splinterMesh.frustumCulled = false;
  const splinters: SmashSplinter[] = [];
  let splinterCursor = 0;

  const up = new THREE.Vector3(0, 1, 0);
  const dir = new THREE.Vector3();
  const quat = new THREE.Quaternion();
  const spinQuat = new THREE.Quaternion();
  const pos = new THREE.Vector3();
  const scale = new THREE.Vector3();
  const mat4 = new THREE.Matrix4();
  const color = new THREE.Color();
  const axX = new THREE.Vector3();
  const axY = new THREE.Vector3();
  const axZ = new THREE.Vector3();

  for (let i = 0; i < MAX_SMASH_SPLINTERS; i++) {
    splinters.push({
      active: false,
      age: 0,
      life: 0.7,
      pos: new THREE.Vector3(),
      vel: new THREE.Vector3(),
      rotAxis: new THREE.Vector3(1, 0, 0),
      spin: 8,
      scale: 1,
    });
    scale.set(0, 0, 0);
    mat4.compose(pos.set(0, 0, 0), quat.identity(), scale);
    splinterMesh.setMatrixAt(i, mat4);
    splinterMesh.setColorAt(i, color.setHex(0x7c5836));
  }
  splinterMesh.instanceMatrix.needsUpdate = true;
  if (splinterMesh.instanceColor) splinterMesh.instanceColor.needsUpdate = true;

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

  // --- Spawn Trees & Biome-Specific Rocks ---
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
      // Scenic ring 40..150 units around spawn (0,0,1) showcasing Oak, Birch, Willow, Cypress & rocks immediately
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
        const broadphaseR = computeRockBroadphaseHorizRadius(desertRockData.verts, sx, sz);
        if (isTooClose({ x: dir.x, y: dir.y, z: dir.z }, broadphaseR, 7.5)) continue;
        pos.copy(dir).multiplyScalar(groundR - 0.08 * sy - 1.0);
        quat.setFromUnitVectors(up, dir);
        spinQuat.setFromAxisAngle(dir, rand() * Math.PI * 2);
        quat.premultiply(spinQuat);
        scale.set(sx, sy, sz);
        mat4.compose(pos, quat, scale);
        desertRocksMesh.setMatrixAt(desertRockCount, mat4);
        color.setHSL(0.065 + rand() * 0.025, 0.52, 0.46 + rand() * 0.14);
        desertRocksMesh.setColorAt(desertRockCount, color);

        axX.set(1, 0, 0).applyQuaternion(quat).normalize();
        axY.set(0, 1, 0).applyQuaternion(quat).normalize();
        axZ.set(0, 0, 1).applyQuaternion(quat).normalize();
        const id = colliderId++;
        obstacleLookup.set(id, { kind: 'rock_desert', index: desertRockCount, baseColor: color.clone() });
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
            triangles: desertRockData.triangles,
          },
        });
        continue;
      } else if (domBiome === 'snow' && snowRockCount < maxSnowRocks) {
        const broadphaseR = computeRockBroadphaseHorizRadius(snowRockData.verts, sx, sz);
        if (isTooClose({ x: dir.x, y: dir.y, z: dir.z }, broadphaseR, 7.5)) continue;
        pos.copy(dir).multiplyScalar(groundR - 0.08 * sy - 1.0);
        quat.setFromUnitVectors(up, dir);
        spinQuat.setFromAxisAngle(dir, rand() * Math.PI * 2);
        quat.premultiply(spinQuat);
        scale.set(sx, sy, sz);
        mat4.compose(pos, quat, scale);
        snowRocksMesh.setMatrixAt(snowRockCount, mat4);
        color.setHSL(0.57, 0.18, 0.30 + rand() * 0.12);
        snowRocksMesh.setColorAt(snowRockCount, color);

        axX.set(1, 0, 0).applyQuaternion(quat).normalize();
        axY.set(0, 1, 0).applyQuaternion(quat).normalize();
        axZ.set(0, 0, 1).applyQuaternion(quat).normalize();
        const id = colliderId++;
        obstacleLookup.set(id, { kind: 'rock_snow', index: snowRockCount, baseColor: color.clone() });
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
            triangles: snowRockData.triangles,
          },
        });
        continue;
      } else if (domBiome === 'grass' && grassRockCount < maxGrassRocks) {
        const broadphaseR = computeRockBroadphaseHorizRadius(grassRockData.verts, sx, sz);
        if (isTooClose({ x: dir.x, y: dir.y, z: dir.z }, broadphaseR, 7.5)) continue;
        pos.copy(dir).multiplyScalar(groundR - 0.08 * sy - 1.0);
        quat.setFromUnitVectors(up, dir);
        spinQuat.setFromAxisAngle(dir, rand() * Math.PI * 2);
        quat.premultiply(spinQuat);
        scale.set(sx, sy, sz);
        mat4.compose(pos, quat, scale);
        grassRocksMesh.setMatrixAt(grassRockCount, mat4);
        color.setHSL(0.25, 0.14, 0.38 + rand() * 0.14);
        grassRocksMesh.setColorAt(grassRockCount, color);

        axX.set(1, 0, 0).applyQuaternion(quat).normalize();
        axY.set(0, 1, 0).applyQuaternion(quat).normalize();
        axZ.set(0, 0, 1).applyQuaternion(quat).normalize();
        const id = colliderId++;
        obstacleLookup.set(id, { kind: 'rock_grass', index: grassRockCount, baseColor: color.clone() });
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
            triangles: grassRockData.triangles,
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
      pos.copy(dir).multiplyScalar(groundR - 0.03 * treeHeight);
      scale.set(xzScale, treeHeight, xzScale);
      mat4.compose(pos, quat, scale);
      snowTrunks.setMatrixAt(snowCount, mat4);
      snowCrowns.setMatrixAt(snowCount, mat4);
      color.setHSL(0.42 + rand() * 0.08, 0.24, 0.32 + rand() * 0.14);
      snowCrowns.setColorAt(snowCount, color);
      const id = colliderId++;
      obstacleLookup.set(id, { kind: 'snow_pine', index: snowCount, baseColor: color.clone() });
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
      pos.copy(dir).multiplyScalar(groundR - 0.025 * treeHeight);
      scale.set(xzScale, treeHeight, xzScale);
      mat4.compose(pos, quat, scale);
      cactiMesh.setMatrixAt(cactiCount, mat4);
      color.setHSL(0.29 + rand() * 0.04, 0.54, 0.29 + rand() * 0.11);
      cactiMesh.setColorAt(cactiCount, color);
      const id = colliderId++;
      obstacleLookup.set(id, { kind: 'cactus', index: cactiCount, baseColor: color.clone() });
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
      // Distribute across all 4 Grass tree species: Oak, Silver Birch, Weeping Willow, Tall Cypress
      const speciesRoll = attempt < 40 ? attempt % 4 : Math.floor(rand() * 4);
      if (speciesRoll === 1 && birchCount < maxGrassBirch) {
        const trunkR = 0.044 * xzScale;
        if (isTooClose({ x: dir.x, y: dir.y, z: dir.z }, trunkR + treeHeight * 0.16, 6.0)) continue;
        pos.copy(dir).multiplyScalar(groundR - 0.025 * treeHeight);
        scale.set(xzScale, treeHeight, xzScale);
        mat4.compose(pos, quat, scale);
        grassBirches.setMatrixAt(birchCount, mat4);
        color.setHSL(0, 0, 0.52 + rand() * 0.12);
        grassBirches.setColorAt(birchCount, color);
        const id = colliderId++;
        obstacleLookup.set(id, { kind: 'grass_birch', index: birchCount, baseColor: new THREE.Color(0x67b849) });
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
        pos.copy(dir).multiplyScalar(groundR - 0.025 * treeHeight);
        scale.set(xzScale, treeHeight, xzScale);
        mat4.compose(pos, quat, scale);
        grassWillows.setMatrixAt(willowCount, mat4);
        color.setHSL(0, 0, 0.52 + rand() * 0.12);
        grassWillows.setColorAt(willowCount, color);
        const id = colliderId++;
        obstacleLookup.set(id, { kind: 'grass_willow', index: willowCount, baseColor: new THREE.Color(0x5ca642) });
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
        pos.copy(dir).multiplyScalar(groundR - 0.025 * treeHeight);
        scale.set(xzScale, treeHeight, xzScale);
        mat4.compose(pos, quat, scale);
        grassCypresses.setMatrixAt(cypressCount, mat4);
        color.setHSL(0, 0, 0.52 + rand() * 0.12);
        grassCypresses.setColorAt(cypressCount, color);
        const id = colliderId++;
        obstacleLookup.set(id, { kind: 'grass_cypress', index: cypressCount, baseColor: new THREE.Color(0x266b34) });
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
        pos.copy(dir).multiplyScalar(groundR - 0.03 * treeHeight);
        scale.set(xzScale, treeHeight, xzScale);
        mat4.compose(pos, quat, scale);
        grassTrunks.setMatrixAt(oakCount, mat4);
        grassCrowns.setMatrixAt(oakCount, mat4);
        color.setHSL(0.26 + (rand() - 0.5) * 0.06, 0.5 + rand() * 0.16, 0.34 + rand() * 0.16);
        grassCrowns.setColorAt(oakCount, color);
        const id = colliderId++;
        obstacleLookup.set(id, { kind: 'grass_oak', index: oakCount, baseColor: color.clone() });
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

  // --- Spawn 15 Distinct Biome-Specific Always-Smashable Plants (0.5 - 4.0 birim) ---
  const plantAttempts = 3600;
  for (let pa = 0; pa < plantAttempts; pa++) {
    if (pa < 120) {
      // Rich meadow ring right near spawn (14..125 units) so all 5 grass plant species appear immediately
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

    pos.copy(dir).multiplyScalar(groundR - 0.04 * plantH);
    quat.setFromUnitVectors(up, dir);
    spinQuat.setFromAxisAngle(dir, rand() * Math.PI * 2);
    quat.premultiply(spinQuat);
    scale.set(plantXZ, plantH, plantXZ);
    mat4.compose(pos, quat, scale);

    plantMeshes[modelIdx].setMatrixAt(count, mat4);
    color.setHSL(0, 0, 0.46 + rand() * 0.12);
    plantMeshes[modelIdx].setColorAt(count, color);

    const id = colliderId++;
    const splinterCol =
      domOffset === 5
        ? new THREE.Color(0x93c5fd)
        : domOffset === 10
          ? new THREE.Color(0x67a66a)
          : new THREE.Color(0x4ca644);
    obstacleLookup.set(id, { kind: 'plant', plantModelIdx: modelIdx, index: count, baseColor: splinterCol });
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

  // --- Build Prop Buckets for Zero-Pop Horizon & Range Culling ---
  const makeBucket = (
    kind: PropBucketKind,
    capacity: number,
    isSmallPlant: boolean,
    primaryMesh: THREE.InstancedMesh,
    secondaryMesh?: THREE.InstancedMesh,
    coloredMesh?: THREE.InstancedMesh,
    plantModelIdx?: number,
  ): PropBucket => {
    const visSlot = new Int32Array(capacity);
    visSlot.fill(-1);
    return {
      kind,
      plantModelIdx,
      capacity,
      count: 0,
      isSmallPlant,
      primaryMesh,
      secondaryMesh,
      coloredMesh,
      dirs: new Float32Array(capacity * 3),
      matrices: new Float32Array(capacity * 16),
      colors: new Float32Array(capacity * 3),
      smashed: new Uint8Array(capacity),
      visSlot,
    };
  };

  const oakBucket = makeBucket('grass_oak', maxGrassOak, false, grassTrunks, grassCrowns, grassCrowns);
  const birchBucket = makeBucket('grass_birch', maxGrassBirch, false, grassBirches, undefined, grassBirches);
  const willowBucket = makeBucket('grass_willow', maxGrassWillow, false, grassWillows, undefined, grassWillows);
  const cypressBucket = makeBucket('grass_cypress', maxGrassCypress, false, grassCypresses, undefined, grassCypresses);
  const snowBucket = makeBucket('snow_pine', maxSnowPines, false, snowTrunks, snowCrowns, snowCrowns);
  const cactusBucket = makeBucket('cactus', maxCacti, false, cactiMesh, undefined, cactiMesh);
  const grassRockBucket = makeBucket('rock_grass', maxGrassRocks, false, grassRocksMesh, undefined, grassRocksMesh);
  const snowRockBucket = makeBucket('rock_snow', maxSnowRocks, false, snowRocksMesh, undefined, snowRocksMesh);
  const desertRockBucket = makeBucket('rock_desert', maxDesertRocks, false, desertRocksMesh, undefined, desertRocksMesh);
  const plantBuckets = plantMeshes.map((pm, mIdx) =>
    makeBucket('plant', maxPerPlantModel, true, pm, undefined, pm, mIdx),
  );

  const allBuckets: PropBucket[] = [
    oakBucket,
    birchBucket,
    willowBucket,
    cypressBucket,
    snowBucket,
    cactusBucket,
    grassRockBucket,
    snowRockBucket,
    desertRockBucket,
    ...plantBuckets,
  ];

  const recordBucketItem = (
    bucket: PropBucket,
    idx: number,
    d: Vec3,
    m: THREE.Matrix4,
    c: THREE.Color,
  ): void => {
    bucket.dirs[idx * 3 + 0] = d.x;
    bucket.dirs[idx * 3 + 1] = d.y;
    bucket.dirs[idx * 3 + 2] = d.z;
    m.toArray(bucket.matrices, idx * 16);
    bucket.colors[idx * 3 + 0] = c.r;
    bucket.colors[idx * 3 + 1] = c.g;
    bucket.colors[idx * 3 + 2] = c.b;
    bucket.visSlot[idx] = idx;
    bucket.count = Math.max(bucket.count, idx + 1);
  };

  // Sync existing initial data cleanly into buckets
  const syncInitialBuckets = () => {
    const tmpM = new THREE.Matrix4();
    const tmpC = new THREE.Color();
    const setFromMesh = (b: PropBucket, cnt: number) => {
      b.count = cnt;
      for (let i = 0; i < cnt; i++) {
        b.primaryMesh.getMatrixAt(i, tmpM);
        tmpM.toArray(b.matrices, i * 16);
        if (b.coloredMesh && b.coloredMesh.instanceColor) {
          b.coloredMesh.getColorAt(i, tmpC);
          b.colors[i * 3 + 0] = tmpC.r;
          b.colors[i * 3 + 1] = tmpC.g;
          b.colors[i * 3 + 2] = tmpC.b;
        }
        b.visSlot[i] = i;
      }
    };
    setFromMesh(oakBucket, oakCount);
    setFromMesh(birchBucket, birchCount);
    setFromMesh(willowBucket, willowCount);
    setFromMesh(cypressBucket, cypressCount);
    setFromMesh(snowBucket, snowCount);
    setFromMesh(cactusBucket, cactiCount);
    setFromMesh(grassRockBucket, grassRockCount);
    setFromMesh(snowRockBucket, snowRockCount);
    setFromMesh(desertRockBucket, desertRockCount);
    for (let m = 0; m < plantBuckets.length; m++) {
      setFromMesh(plantBuckets[m], plantCounts[m]);
    }
    for (let i = 0; i < colliders.length; i++) {
      const col = colliders[i];
      const ref = obstacleLookup.get(col.id);
      if (!ref) continue;
      let b: PropBucket | null = null;
      if (ref.kind === 'grass_oak') b = oakBucket;
      else if (ref.kind === 'grass_birch') b = birchBucket;
      else if (ref.kind === 'grass_willow') b = willowBucket;
      else if (ref.kind === 'grass_cypress') b = cypressBucket;
      else if (ref.kind === 'snow_pine') b = snowBucket;
      else if (ref.kind === 'cactus') b = cactusBucket;
      else if (ref.kind === 'rock_grass') b = grassRockBucket;
      else if (ref.kind === 'rock_snow') b = snowRockBucket;
      else if (ref.kind === 'rock_desert') b = desertRockBucket;
      else if (ref.kind === 'plant' && ref.plantModelIdx !== undefined) b = plantBuckets[ref.plantModelIdx];
      if (b) {
        b.dirs[ref.index * 3 + 0] = col.dir.x;
        b.dirs[ref.index * 3 + 1] = col.dir.y;
        b.dirs[ref.index * 3 + 2] = col.dir.z;
      }
    }
  };
  void recordBucketItem;
  syncInitialBuckets();

  grassTrunks.count = oakCount;
  grassCrowns.count = oakCount;
  grassBirches.count = birchCount;
  grassWillows.count = willowCount;
  grassCypresses.count = cypressCount;
  snowTrunks.count = snowCount;
  snowCrowns.count = snowCount;
  cactiMesh.count = cactiCount;
  grassRocksMesh.count = grassRockCount;
  snowRocksMesh.count = snowRockCount;
  desertRocksMesh.count = desertRockCount;

  const finalizeMesh = (m: THREE.InstancedMesh) => {
    m.instanceMatrix.needsUpdate = true;
    if (m.instanceColor) m.instanceColor.needsUpdate = true;
    m.computeBoundingSphere();
    group.add(m);
  };

  finalizeMesh(grassTrunks);
  finalizeMesh(grassCrowns);
  finalizeMesh(grassBirches);
  finalizeMesh(grassWillows);
  finalizeMesh(grassCypresses);
  finalizeMesh(snowTrunks);
  finalizeMesh(snowCrowns);
  finalizeMesh(cactiMesh);
  finalizeMesh(grassRocksMesh);
  finalizeMesh(snowRocksMesh);
  finalizeMesh(desertRocksMesh);

  for (let i = 0; i < plantMeshes.length; i++) {
    plantMeshes[i].count = plantCounts[i];
    finalizeMesh(plantMeshes[i]);
  }
  group.add(splinterMesh);

  const zeroMatrix = new THREE.Matrix4().makeScale(0, 0, 0);
  const tmpMat = new THREE.Matrix4();
  const tmpPos = new THREE.Vector3();
  const tmpQuat = new THREE.Quaternion();
  const tmpScale = new THREE.Vector3();
  const tmpRadialUp = new THREE.Vector3();
  const tmpImpactVec = new THREE.Vector3();
  const tmpSplinterRadial = new THREE.Vector3();
  const smashedHistory: { entry: ObstacleInstanceRef; colliderId: number; bucket: PropBucket }[] = [];

  const getBucketForEntry = (entry: ObstacleInstanceRef): PropBucket | null => {
    if (entry.kind === 'grass_oak') return oakBucket;
    if (entry.kind === 'grass_birch') return birchBucket;
    if (entry.kind === 'grass_willow') return willowBucket;
    if (entry.kind === 'grass_cypress') return cypressBucket;
    if (entry.kind === 'snow_pine') return snowBucket;
    if (entry.kind === 'cactus') return cactusBucket;
    if (entry.kind === 'rock_grass') return grassRockBucket;
    if (entry.kind === 'rock_snow') return snowRockBucket;
    if (entry.kind === 'rock_desert') return desertRockBucket;
    if (entry.kind === 'plant' && entry.plantModelIdx !== undefined) {
      return plantBuckets[entry.plantModelIdx] ?? null;
    }
    return null;
  };

  let lastCamDir: Vec3 = { x: 0, y: 0, z: 1 };
  let lastCamDist = 640;
  let lastBallRadius = BALL_RADIUS_UNITS;
  let visDirty = true;

  const updateVisibility = (
    camUnitDir: Vec3,
    camDistFromCenter: number,
    playerBallRadius: number,
  ): void => {
    if (!visDirty) {
      const dirDot =
        camUnitDir.x * lastCamDir.x +
        camUnitDir.y * lastCamDir.y +
        camUnitDir.z * lastCamDir.z;
      if (
        dirDot > 0.9992 &&
        Math.abs(camDistFromCenter - lastCamDist) < 2.5 &&
        Math.abs(playerBallRadius - lastBallRadius) < 0.75
      ) {
        return;
      }
    }
    const forceRewrite = visDirty;
    visDirty = false;
    lastCamDir = { x: camUnitDir.x, y: camUnitDir.y, z: camUnitDir.z };
    lastCamDist = camDistFromCenter;
    lastBallRadius = playerBallRadius;

    const horizonCos =
      PLANET_BASE_RADIUS / Math.max(PLANET_BASE_RADIUS + 5, camDistFromCenter);
    const treeMinDot = Math.max(-0.85, horizonCos - 0.42);
    const plantArcRange = Math.max(150, Math.min(380, 130 + playerBallRadius * 3.5));
    const plantMinDot = Math.max(
      treeMinDot,
      Math.cos(Math.min(Math.PI, plantArcRange / PLANET_BASE_RADIUS)),
    );

    const cx = camUnitDir.x;
    const cy = camUnitDir.y;
    const cz = camUnitDir.z;

    for (let bIdx = 0; bIdx < allBuckets.length; bIdx++) {
      const b = allBuckets[bIdx];
      const prevVisCount = b.primaryMesh.count;
      const minDot = b.isSmallPlant ? plantMinDot : treeMinDot;
      const pMatArr = b.primaryMesh.instanceMatrix.array as Float32Array;
      const sMatArr = b.secondaryMesh
        ? (b.secondaryMesh.instanceMatrix.array as Float32Array)
        : null;
      const colArr = b.coloredMesh?.instanceColor
        ? (b.coloredMesh.instanceColor.array as Float32Array)
        : null;

      let bucketDirty = forceRewrite;
      let visCount = 0;
      for (let i = 0; i < b.count; i++) {
        if (b.smashed[i]) {
          if (b.visSlot[i] !== -1) {
            b.visSlot[i] = -1;
            bucketDirty = true;
          }
          continue;
        }
        const dOff = i * 3;
        const dot = b.dirs[dOff] * cx + b.dirs[dOff + 1] * cy + b.dirs[dOff + 2] * cz;
        if (dot < minDot) {
          if (b.visSlot[i] !== -1) {
            b.visSlot[i] = -1;
            bucketDirty = true;
          }
          continue;
        }

        const slot = visCount++;
        if (b.visSlot[i] !== slot) {
          b.visSlot[i] = slot;
          bucketDirty = true;
        }
        if (bucketDirty) {
          const mSrc = i * 16;
          const mDst = slot * 16;
          for (let k = 0; k < 16; k++) {
            const val = b.matrices[mSrc + k];
            pMatArr[mDst + k] = val;
            if (sMatArr) sMatArr[mDst + k] = val;
          }
          if (colArr) {
            const cDst = slot * 3;
            colArr[cDst + 0] = b.colors[dOff + 0];
            colArr[cDst + 1] = b.colors[dOff + 1];
            colArr[cDst + 2] = b.colors[dOff + 2];
          }
        }
      }

      const countChanged = visCount !== prevVisCount;
      b.primaryMesh.count = visCount;
      if (b.secondaryMesh) {
        b.secondaryMesh.count = visCount;
      }
      if ((bucketDirty || countChanged) && visCount > 0) {
        b.primaryMesh.instanceMatrix.clearUpdateRanges();
        b.primaryMesh.instanceMatrix.addUpdateRange(0, visCount * 16);
        b.primaryMesh.instanceMatrix.needsUpdate = true;
        if (b.secondaryMesh) {
          b.secondaryMesh.instanceMatrix.clearUpdateRanges();
          b.secondaryMesh.instanceMatrix.addUpdateRange(0, visCount * 16);
          b.secondaryMesh.instanceMatrix.needsUpdate = true;
        }
        if (b.coloredMesh?.instanceColor) {
          b.coloredMesh.instanceColor.clearUpdateRanges();
          b.coloredMesh.instanceColor.addUpdateRange(0, visCount * 3);
          b.coloredMesh.instanceColor.needsUpdate = true;
        }
      }
    }
  };

  const getVisibleCount = (): number => {
    let total = 0;
    for (let i = 0; i < allBuckets.length; i++) {
      total += allBuckets[i].primaryMesh.count;
    }
    return total;
  };

  const woodColor = new THREE.Color(0x7c5836);
  const smashObstacleByColliderId = (id: number, impactDir: Vec3): void => {
    const entry = obstacleLookup.get(id);
    if (!entry) return;
    obstacleLookup.delete(id);

    const bucket = getBucketForEntry(entry);
    if (!bucket) return;

    bucket.smashed[entry.index] = 1;
    tmpMat.fromArray(bucket.matrices, entry.index * 16);

    const activeSlot = bucket.visSlot[entry.index];
    if (activeSlot >= 0) {
      bucket.visSlot[entry.index] = -1;
      bucket.primaryMesh.setMatrixAt(activeSlot, zeroMatrix);
      bucket.primaryMesh.instanceMatrix.clearUpdateRanges();
      bucket.primaryMesh.instanceMatrix.addUpdateRange(activeSlot * 16, 16);
      bucket.primaryMesh.instanceMatrix.needsUpdate = true;
      if (bucket.secondaryMesh) {
        bucket.secondaryMesh.setMatrixAt(activeSlot, zeroMatrix);
        bucket.secondaryMesh.instanceMatrix.clearUpdateRanges();
        bucket.secondaryMesh.instanceMatrix.addUpdateRange(activeSlot * 16, 16);
        bucket.secondaryMesh.instanceMatrix.needsUpdate = true;
      }
    }
    smashedHistory.push({ entry, colliderId: id, bucket });

    tmpMat.decompose(tmpPos, tmpQuat, tmpScale);
    const obsH = Math.max(0.5, tmpScale.y);
    tmpRadialUp.copy(tmpPos).normalize();
    tmpImpactVec.set(impactDir.x, impactDir.y, impactDir.z);
    if (tmpImpactVec.lengthSq() > 1e-6) {
      tmpImpactVec.normalize();
    } else {
      tmpImpactVec.set(0, 0, 0);
    }

    const isRock =
      entry.kind === 'rock_grass' || entry.kind === 'rock_snow' || entry.kind === 'rock_desert';
    const shardColor =
      isRock || entry.kind === 'cactus' || entry.kind === 'plant' ? entry.baseColor : woodColor;
    const shardCount = entry.kind === 'plant' ? 4 : 10;

    for (let k = 0; k < shardCount; k++) {
      const slot = splinterCursor;
      const sp = splinters[slot];
      splinterCursor = (splinterCursor + 1) % MAX_SMASH_SPLINTERS;
      sp.active = true;
      sp.age = 0;
      sp.life = entry.kind === 'plant' ? 0.45 + rand() * 0.25 : 0.65 + rand() * 0.45;
      sp.pos.copy(tmpPos).addScaledVector(tmpRadialUp, obsH * (0.2 + rand() * 0.55));
      sp.vel
        .set(rand() - 0.5, rand() - 0.5, rand() - 0.5)
        .normalize()
        .multiplyScalar(entry.kind === 'plant' ? 6 + rand() * 6 : 12 + rand() * 14)
        .addScaledVector(tmpImpactVec, entry.kind === 'plant' ? 7 : 16)
        .addScaledVector(tmpRadialUp, entry.kind === 'plant' ? 6 + rand() * 4 : 12 + rand() * 8);
      sp.rotAxis.set(rand() - 0.5, rand() - 0.5, rand() - 0.5).normalize();
      sp.spin = 6 + rand() * 8;
      sp.scale = entry.kind === 'plant' ? 0.35 + obsH * 0.14 : 0.8 + obsH * 0.08;
      splinterMesh.setColorAt(slot, shardColor);
    }
    if (splinterMesh.instanceColor) splinterMesh.instanceColor.needsUpdate = true;
  };

  const stepEffects = (dt: number): void => {
    let dirty = false;
    for (let i = 0; i < MAX_SMASH_SPLINTERS; i++) {
      const sp = splinters[i];
      if (!sp.active) continue;
      dirty = true;
      sp.age += dt;
      if (sp.age >= sp.life) {
        sp.active = false;
        splinterMesh.setMatrixAt(i, zeroMatrix);
      } else {
        sp.pos.addScaledVector(sp.vel, dt);
        tmpSplinterRadial.copy(sp.pos).normalize();
        sp.vel.addScaledVector(tmpSplinterRadial, -26 * dt);
        const fade = Math.max(0.01, 1 - sp.age / sp.life);
        tmpQuat.setFromAxisAngle(sp.rotAxis, sp.age * sp.spin);
        tmpScale.setScalar(sp.scale * fade);
        tmpMat.compose(sp.pos, tmpQuat, tmpScale);
        splinterMesh.setMatrixAt(i, tmpMat);
      }
    }
    if (dirty) {
      splinterMesh.instanceMatrix.needsUpdate = true;
    }
  };

  const restoreAllObstacles = (): void => {
    for (let i = 0; i < colliders.length; i++) {
      colliders[i].destroyed = false;
    }
    for (let i = 0; i < smashedHistory.length; i++) {
      const { entry, colliderId: cid, bucket } = smashedHistory[i];
      obstacleLookup.set(cid, entry);
      bucket.smashed[entry.index] = 0;
    }
    for (let i = 0; i < MAX_SMASH_SPLINTERS; i++) {
      splinters[i].active = false;
      splinterMesh.setMatrixAt(i, zeroMatrix);
    }
    splinterMesh.instanceMatrix.needsUpdate = true;
    smashedHistory.length = 0;
    for (let bIdx = 0; bIdx < allBuckets.length; bIdx++) {
      allBuckets[bIdx].visSlot.fill(-1);
    }
    visDirty = true;
    updateVisibility(lastCamDir, lastCamDist, lastBallRadius);
  };

  let curPlantsShadow = enableShadows;
  let curPropsShadow = enableShadows;
  const setShadowTier = (plantsCast: boolean, propsCast: boolean): void => {
    if (plantsCast !== curPlantsShadow) {
      curPlantsShadow = plantsCast;
      for (let i = 0; i < plantMeshes.length; i++) {
        plantMeshes[i].castShadow = plantsCast;
        plantMeshes[i].receiveShadow = plantsCast;
      }
    }
    if (propsCast !== curPropsShadow) {
      curPropsShadow = propsCast;
      const propMeshes = [
        grassTrunks,
        grassCrowns,
        grassBirches,
        grassWillows,
        grassCypresses,
        snowTrunks,
        snowCrowns,
        cactiMesh,
        grassRocksMesh,
        snowRocksMesh,
        desertRocksMesh,
      ];
      for (let i = 0; i < propMeshes.length; i++) {
        propMeshes[i].castShadow = propsCast;
        propMeshes[i].receiveShadow = propsCast;
      }
    }
  };

  const markShadowMaterialsDirty = (): void => {
    grassTrunkMat.needsUpdate = true;
    grassCrownMat.needsUpdate = true;
    vertexColoredMat.needsUpdate = true;
    snowTrunkMat.needsUpdate = true;
    snowCrownMat.needsUpdate = true;
    cactusMat.needsUpdate = true;
    rockMat.needsUpdate = true;
  };

  const setSunDirection = (dir: Vec3): void => {
    propSunDirUniform.value.set(dir.x, dir.y, dir.z);
    if (propSunDirUniform.value.lengthSq() > 1e-6) {
      propSunDirUniform.value.normalize();
    }
  };

  const setStaticMatricesEnabled = (enabled: boolean): void => {
    const staticMeshes: THREE.Object3D[] = [
      group,
      grassTrunks,
      grassCrowns,
      grassBirches,
      grassWillows,
      grassCypresses,
      snowTrunks,
      snowCrowns,
      cactiMesh,
      grassRocksMesh,
      snowRocksMesh,
      desertRocksMesh,
      splinterMesh,
      ...plantMeshes,
    ];
    for (let i = 0; i < staticMeshes.length; i++) {
      const obj = staticMeshes[i];
      obj.updateMatrix();
      obj.matrixAutoUpdate = !enabled;
    }
    group.updateMatrixWorld(true);
  };

  return {
    group,
    colliders,
    smashObstacleByColliderId,
    restoreAllObstacles,
    setShadowTier,
    setStaticMatricesEnabled,
    markShadowMaterialsDirty,
    setSunDirection,
    updateVisibility,
    getVisibleCount,
    stepEffects,
    dispose: () => {
      barkTex.dispose();
      foliageTex.dispose();
      rockTex.dispose();
      grassTrunkGeo.dispose();
      grassTrunkMat.dispose();
      grassCrownGeo.dispose();
      grassCrownMat.dispose();
      birchGeo.dispose();
      willowGeo.dispose();
      cypressGeo.dispose();
      vertexColoredMat.dispose();
      snowTrunkGeo.dispose();
      snowTrunkMat.dispose();
      snowCrownGeo.dispose();
      snowCrownMat.dispose();
      cactusGeo.dispose();
      cactusMat.dispose();
      grassRockGeo.dispose();
      snowRockGeo.dispose();
      desertRockGeo.dispose();
      rockMat.dispose();
      allPlantGeos.forEach((g) => g.dispose());
      splinterGeo.dispose();
      splinterMat.dispose();
    },
  };
}

export interface OrbRecord {
  dir: Vec3;
  groundR: number;
  phase: number;
  worldX: number;
  worldY: number;
  worldZ: number;
  baseX: number;
  baseY: number;
  baseZ: number;
  beamQx: number;
  beamQy: number;
  beamQz: number;
  beamQw: number;
  pendingUntil?: number;
}

interface PickupSpark {
  active: boolean;
  age: number;
  life: number;
  pos: THREE.Vector3;
  vel: THREE.Vector3;
}

const MAX_ORB_SPARKS = 64;

/**
 * Manages 500 collectible 1x1x1 birim (radius = 0.5) energy orbs with tall vertical
 * light beams (`ORB_BEAM_HEIGHT = 168`) so large grown balls can spot them from afar.
 */
export class EnergyOrbManager {
  public readonly group = new THREE.Group();

  private readonly orbGeo: THREE.SphereGeometry;
  private readonly orbMat: THREE.MeshStandardMaterial;
  private readonly orbMesh: THREE.InstancedMesh;

  private readonly haloGeo: THREE.TorusGeometry;
  private readonly haloMat: THREE.MeshBasicMaterial;
  private readonly haloMesh: THREE.InstancedMesh;

  private readonly beamGeo: THREE.CylinderGeometry;
  private readonly beamMat: THREE.ShaderMaterial;
  private readonly beamMesh: THREE.InstancedMesh;

  private readonly sparkGeo: THREE.OctahedronGeometry;
  private readonly sparkMat: THREE.MeshBasicMaterial;
  private readonly sparkMesh: THREE.InstancedMesh;
  private readonly sparks: PickupSpark[] = [];
  private sparkCursor = 0;

  private readonly orbs: OrbRecord[] = [];
  private readonly orbBaseColors = new Float32Array(ENERGY_ORB_COUNT * 3);
  private readonly orbGridDim = 14;
  private readonly orbGridScale = 6.5; // ~87u cell width on unit sphere
  private readonly orbBuckets: number[][] = Array.from({ length: 14 * 14 * 14 }, () => []);
  private readonly orbCellIdx = new Int16Array(ENERGY_ORB_COUNT).fill(-1);
  private readonly nearbyScratch: ObstacleCollider[] = [];
  private rng = seededRandom(9941);
  private orbsVisDirty = true;
  private lastOrbCamDir: Vec3 = { x: 0, y: 0, z: 1 };
  private lastOrbCamDist = -1;

  private readonly _up = new THREE.Vector3(0, 1, 0);
  private readonly _dir = new THREE.Vector3();
  private readonly _pos = new THREE.Vector3();
  private readonly _quat = new THREE.Quaternion();
  private readonly _beamQuat = new THREE.Quaternion();
  private readonly _spin = new THREE.Quaternion();
  private readonly _tilt = new THREE.Quaternion();
  private readonly _scale = new THREE.Vector3(1, 1, 1);
  private readonly _mat4 = new THREE.Matrix4();

  constructor(colliderGrid: SpatialColliderGrid) {
    this.orbGeo = new THREE.SphereGeometry(ENERGY_ORB_RADIUS, 12, 8);
    this.orbMat = new THREE.MeshStandardMaterial({
      color: 0x67e8f9,
      emissive: 0x06b6d4,
      emissiveIntensity: 0.78,
      roughness: 0.18,
      metalness: 0.25,
    });
    this.orbMesh = new THREE.InstancedMesh(this.orbGeo, this.orbMat, ENERGY_ORB_COUNT);
    this.orbMesh.frustumCulled = false;

    this.haloGeo = new THREE.TorusGeometry(ENERGY_ORB_RADIUS * 1.28, 0.042, 6, 14);
    this.haloMat = new THREE.MeshBasicMaterial({
      color: 0xfde047,
      transparent: true,
      opacity: 0.58,
    });
    this.haloMesh = new THREE.InstancedMesh(this.haloGeo, this.haloMat, ENERGY_ORB_COUNT);
    this.haloMesh.frustumCulled = false;
    this.haloMesh.renderOrder = 1;

    this.beamGeo = new THREE.CylinderGeometry(0.11, 0.36, ORB_BEAM_HEIGHT, 8, 1, true);
    this.beamGeo.translate(0, ORB_BEAM_HEIGHT * 0.5, 0);
    this.beamMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      uniforms: {
        uTime: { value: 0 },
      },
      vertexShader: `
        varying vec2 vUv;
        void main() {
          vUv = uv;
          vec4 mvPos = modelViewMatrix * instanceMatrix * vec4(position, 1.0);
          gl_Position = projectionMatrix * mvPos;
        }
      `,
      fragmentShader: `
        uniform float uTime;
        varying vec2 vUv;
        void main() {
          float fadeUp = pow(clamp(1.0 - vUv.y, 0.0, 1.0), 1.5);
          float pulse = 0.80 + 0.20 * sin(uTime * 3.0 - vUv.y * 8.0);
          float baseHot = smoothstep(0.18, 0.0, vUv.y);
          vec3 beamCol = mix(vec3(0.20, 0.85, 1.0), vec3(0.95, 0.98, 0.70), baseHot * 0.6);
          float alpha = fadeUp * pulse * (0.20 + baseHot * 0.24);
          gl_FragColor = vec4(beamCol * alpha, alpha);
        }
      `,
    });
    this.beamMesh = new THREE.InstancedMesh(this.beamGeo, this.beamMat, ENERGY_ORB_COUNT);
    this.beamMesh.frustumCulled = false;
    this.beamMesh.renderOrder = 1;

    this.sparkGeo = new THREE.OctahedronGeometry(0.18, 0);
    this.sparkMat = new THREE.MeshBasicMaterial({ color: 0x67e8f9 });
    this.sparkMesh = new THREE.InstancedMesh(this.sparkGeo, this.sparkMat, MAX_ORB_SPARKS);
    this.sparkMesh.frustumCulled = false;

    for (let i = 0; i < MAX_ORB_SPARKS; i++) {
      this.sparks.push({
        active: false,
        age: 0,
        life: 0.45,
        pos: new THREE.Vector3(),
        vel: new THREE.Vector3(),
      });
      this._scale.set(0, 0, 0);
      this._mat4.compose(this._pos.set(0, 0, 0), this._quat.identity(), this._scale);
      this.sparkMesh.setMatrixAt(i, this._mat4);
    }
    this.sparkMesh.instanceMatrix.needsUpdate = true;

    const color = new THREE.Color();
    for (let i = 0; i < ENERGY_ORB_COUNT; i++) {
      const dir =
        i < 10
          ? this.findNearSpawnOrbDir(i, colliderGrid)
          : this.findRandomOrbDir(null, 0, colliderGrid);
      const groundR = terrainRadiusAt(dir.x, dir.y, dir.z);
      const orbR = groundR + ENERGY_ORB_RADIUS + 0.36;
      this._dir.set(dir.x, dir.y, dir.z);
      this._beamQuat.setFromUnitVectors(this._up, this._dir);
      const bx = dir.x * orbR;
      const by = dir.y * orbR;
      const bz = dir.z * orbR;
      this.orbs.push({
        dir,
        groundR,
        phase: this.rng() * Math.PI * 2,
        worldX: bx,
        worldY: by,
        worldZ: bz,
        baseX: bx,
        baseY: by,
        baseZ: bz,
        beamQx: this._beamQuat.x,
        beamQy: this._beamQuat.y,
        beamQz: this._beamQuat.z,
        beamQw: this._beamQuat.w,
      });
      this.updateOrbBucket(i, dir);

      color.setHSL(0.49 + (this.rng() - 0.5) * 0.06, 0.92, 0.62);
      this.orbBaseColors[i * 3 + 0] = color.r;
      this.orbBaseColors[i * 3 + 1] = color.g;
      this.orbBaseColors[i * 3 + 2] = color.b;
      this.orbMesh.setColorAt(i, color);
    }
    if (this.orbMesh.instanceColor) this.orbMesh.instanceColor.needsUpdate = true;

    this.group.add(this.orbMesh);
    this.group.add(this.haloMesh);
    this.group.add(this.beamMesh);
    this.group.add(this.sparkMesh);
    this.syncOrbTransforms(0);
  }

  public getOrbsReadonly(): readonly OrbRecord[] {
    return this.orbs;
  }

  public getOrbDirsSnapshot(): Vec3[] {
    return this.orbs.map((o) => ({ x: o.dir.x, y: o.dir.y, z: o.dir.z }));
  }

  public setAllOrbs(dirs: Vec3[]): void {
    const count = Math.min(this.orbs.length, dirs.length);
    for (let i = 0; i < count; i++) {
      this.setOrbAt(i, dirs[i]);
    }
  }

  private quantizeOrbCoord(v: number): number {
    const q = Math.floor((v + 1.05) * this.orbGridScale);
    return q < 0 ? 0 : q >= this.orbGridDim ? this.orbGridDim - 1 : q;
  }

  private orbCellIndex(dir: Vec3): number {
    const ix = this.quantizeOrbCoord(dir.x);
    const iy = this.quantizeOrbCoord(dir.y);
    const iz = this.quantizeOrbCoord(dir.z);
    return (ix * this.orbGridDim + iy) * this.orbGridDim + iz;
  }

  private updateOrbBucket(orbIdx: number, dir: Vec3): void {
    const newCell = this.orbCellIndex(dir);
    const oldCell = this.orbCellIdx[orbIdx];
    if (oldCell === newCell) return;
    if (oldCell >= 0) {
      const oldList = this.orbBuckets[oldCell];
      const pos = oldList.indexOf(orbIdx);
      if (pos >= 0) {
        const last = oldList.pop()!;
        if (pos < oldList.length) oldList[pos] = last;
      }
    }
    this.orbBuckets[newCell].push(orbIdx);
    this.orbCellIdx[orbIdx] = newCell;
  }

  public setOrbAt(index: number, dir: Vec3): void {
    const orb = this.orbs[index];
    if (!orb) return;
    const groundR = terrainRadiusAt(dir.x, dir.y, dir.z);
    const orbR = groundR + ENERGY_ORB_RADIUS + 0.36;
    this._dir.set(dir.x, dir.y, dir.z);
    this._beamQuat.setFromUnitVectors(this._up, this._dir);
    const bx = dir.x * orbR;
    const by = dir.y * orbR;
    const bz = dir.z * orbR;
    orb.dir = { x: dir.x, y: dir.y, z: dir.z };
    orb.groundR = groundR;
    orb.worldX = bx;
    orb.worldY = by;
    orb.worldZ = bz;
    orb.baseX = bx;
    orb.baseY = by;
    orb.baseZ = bz;
    orb.beamQx = this._beamQuat.x;
    orb.beamQy = this._beamQuat.y;
    orb.beamQz = this._beamQuat.z;
    orb.beamQw = this._beamQuat.w;
    orb.pendingUntil = 0;
    this.updateOrbBucket(index, orb.dir);
    this.orbsVisDirty = true;
  }

  private isClearOfObstacles(dir: Vec3, groundR: number, grid: SpatialColliderGrid): boolean {
    grid.queryNearby(dir, this.nearbyScratch);
    for (let i = 0; i < this.nearbyScratch.length; i++) {
      const obs = this.nearbyScratch[i];
      if (obs.kind === 'plant') continue;
      const d = Math.hypot(
        dir.x * groundR - obs.dir.x * groundR,
        dir.y * groundR - obs.dir.y * groundR,
        dir.z * groundR - obs.dir.z * groundR,
      );
      if (d < obs.radius + ENERGY_ORB_RADIUS + 1.5) {
        return false;
      }
    }
    return true;
  }

  public resetOrbsForSolo(
    colliderGrid: SpatialColliderGrid,
    playerDir: Vec3 = { x: 0, y: 0, z: 1 },
    playerFwd?: Vec3,
  ): void {
    for (let i = 0; i < MAX_ORB_SPARKS; i++) {
      this.sparks[i].active = false;
      this._scale.set(0, 0, 0);
      this._mat4.compose(this._pos.set(0, 0, 0), this._quat.identity(), this._scale);
      this.sparkMesh.setMatrixAt(i, this._mat4);
    }
    this.sparkMesh.instanceMatrix.needsUpdate = true;

    for (let i = 0; i < this.orbs.length; i++) {
      const dir =
        i < 10
          ? this.findNearSpawnOrbDir(i, colliderGrid, playerDir, playerFwd)
          : this.findRandomOrbDir(playerDir, 20, colliderGrid);
      this.setOrbAt(i, dir);
    }
  }

  private findNearSpawnOrbDir(
    index: number,
    grid: SpatialColliderGrid,
    centerDir: Vec3 = { x: 0, y: 0, z: 1 },
    centerFwd?: Vec3,
  ): Vec3 {
    const ref: Vec3 =
      Math.abs(centerDir.y) < 0.9 ? { x: 0, y: 1, z: 0 } : { x: 1, y: 0, z: 0 };
    let tanU: Vec3;
    if (centerFwd) {
      const dp =
        centerFwd.x * centerDir.x + centerFwd.y * centerDir.y + centerFwd.z * centerDir.z;
      const px = centerFwd.x - dp * centerDir.x;
      const py = centerFwd.y - dp * centerDir.y;
      const pz = centerFwd.z - dp * centerDir.z;
      const plen = Math.hypot(px, py, pz);
      if (plen > 1e-4) {
        tanU = { x: px / plen, y: py / plen, z: pz / plen };
      } else {
        const cx = ref.y * centerDir.z - ref.z * centerDir.y;
        const cy = ref.z * centerDir.x - ref.x * centerDir.z;
        const cz = ref.x * centerDir.y - ref.y * centerDir.x;
        const cl = Math.hypot(cx, cy, cz) || 1;
        tanU = { x: cx / cl, y: cy / cl, z: cz / cl };
      }
    } else {
      const cx = ref.y * centerDir.z - ref.z * centerDir.y;
      const cy = ref.z * centerDir.x - ref.x * centerDir.z;
      const cz = ref.x * centerDir.y - ref.y * centerDir.x;
      const cl = Math.hypot(cx, cy, cz) || 1;
      tanU = { x: cx / cl, y: cy / cl, z: cz / cl };
    }
    const vx = centerDir.y * tanU.z - centerDir.z * tanU.y;
    const vy = centerDir.z * tanU.x - centerDir.x * tanU.z;
    const vz = centerDir.x * tanU.y - centerDir.y * tanU.x;
    const vl = Math.hypot(vx, vy, vz) || 1;
    const tanV: Vec3 = { x: vx / vl, y: vy / vl, z: vz / vl };

    if (index === 0) {
      const distAng = 0.024;
      const s = Math.sin(distAng);
      const c = Math.cos(distAng);
      const dir: Vec3 = {
        x: centerDir.x * c + tanU.x * s,
        y: centerDir.y * c + tanU.y * s,
        z: centerDir.z * c + tanU.z * s,
      };
      const len = Math.hypot(dir.x, dir.y, dir.z) || 1;
      return { x: dir.x / len, y: dir.y / len, z: dir.z / len };
    }

    const baseAngle = (index - 4) * 0.24;
    for (let tries = 0; tries < 25; tries++) {
      const ang = baseAngle + (this.rng() - 0.5) * 0.22;
      const distAng = 0.036 + index * 0.011 + this.rng() * 0.014;
      const s = Math.sin(distAng);
      const c = Math.cos(distAng);
      const ca = Math.cos(ang);
      const sa = Math.sin(ang);
      const dir: Vec3 = {
        x: centerDir.x * c + (tanU.x * ca + tanV.x * sa) * s,
        y: centerDir.y * c + (tanU.y * ca + tanV.y * sa) * s,
        z: centerDir.z * c + (tanU.z * ca + tanV.z * sa) * s,
      };
      const len = Math.hypot(dir.x, dir.y, dir.z) || 1;
      dir.x /= len;
      dir.y /= len;
      dir.z /= len;
      const groundR = terrainRadiusAt(dir.x, dir.y, dir.z);
      if (this.isClearOfObstacles(dir, groundR, grid)) {
        return dir;
      }
    }
    return this.findRandomOrbDir(centerDir, 20, grid);
  }

  private findRandomOrbDir(
    avoidDir: Vec3 | null,
    minAvoidDist: number,
    grid: SpatialColliderGrid,
  ): Vec3 {
    for (let tries = 0; tries < 36; tries++) {
      const u = this.rng() * 2 - 1;
      const theta = this.rng() * Math.PI * 2;
      const s = Math.sqrt(1 - u * u);
      const dir: Vec3 = {
        x: Math.cos(theta) * s,
        y: u,
        z: Math.sin(theta) * s,
      };
      const groundR = terrainRadiusAt(dir.x, dir.y, dir.z);
      if (avoidDir && minAvoidDist > 0) {
        const distFromBall =
          Math.hypot(dir.x - avoidDir.x, dir.y - avoidDir.y, dir.z - avoidDir.z) * groundR;
        if (distFromBall < minAvoidDist) continue;
      }
      if (this.isClearOfObstacles(dir, groundR, grid)) {
        return dir;
      }
    }
    const u = this.rng() * 2 - 1;
    const theta = this.rng() * Math.PI * 2;
    const s = Math.sqrt(1 - u * u);
    return { x: Math.cos(theta) * s, y: u, z: Math.sin(theta) * s };
  }

  public emitBurstSparks(wx: number, wy: number, wz: number, dir: Vec3): void {
    for (let k = 0; k < 8; k++) {
      const sp = this.sparks[this.sparkCursor];
      this.sparkCursor = (this.sparkCursor + 1) % MAX_ORB_SPARKS;
      sp.active = true;
      sp.age = 0;
      sp.life = 0.35 + this.rng() * 0.25;
      sp.pos.set(wx, wy, wz);
      sp.vel
        .set(this.rng() - 0.5, this.rng() - 0.5, this.rng() - 0.5)
        .normalize()
        .multiplyScalar(6 + this.rng() * 6)
        .addScaledVector(this._up.set(dir.x, dir.y, dir.z), 4.0);
    }
    this._up.set(0, 1, 0);
  }

  private syncOrbTransforms(
    elapsedTime: number,
    camUnitDir?: Vec3,
    camDistFromCenter?: number,
  ): void {
    const beamMinDot =
      camUnitDir && camDistFromCenter
        ? Math.max(-0.95, PLANET_BASE_RADIUS / Math.max(PLANET_BASE_RADIUS + 5, camDistFromCenter) - 0.56)
        : -2.0;
    const haloMinDot =
      camUnitDir && camDistFromCenter
        ? Math.max(beamMinDot, Math.cos(Math.min(Math.PI, 240 / PLANET_BASE_RADIUS)))
        : -2.0;

    let beamOrColorDirty = this.orbsVisDirty || !camUnitDir;
    if (!beamOrColorDirty && camUnitDir) {
      const camDot =
        camUnitDir.x * this.lastOrbCamDir.x +
        camUnitDir.y * this.lastOrbCamDir.y +
        camUnitDir.z * this.lastOrbCamDir.z;
      if (
        camDot < 0.9994 ||
        Math.abs((camDistFromCenter ?? 0) - this.lastOrbCamDist) > 2.0
      ) {
        beamOrColorDirty = true;
      }
    }
    if (beamOrColorDirty && camUnitDir) {
      this.lastOrbCamDir.x = camUnitDir.x;
      this.lastOrbCamDir.y = camUnitDir.y;
      this.lastOrbCamDir.z = camUnitDir.z;
      this.lastOrbCamDist = camDistFromCenter ?? 0;
    }
    this.orbsVisDirty = false;

    const colorArr = this.orbMesh.instanceColor
      ? (this.orbMesh.instanceColor.array as Float32Array)
      : null;

    let visIdx = 0;
    let haloIdx = 0;
    this._scale.set(1, 1, 1);

    for (let i = 0; i < ENERGY_ORB_COUNT; i++) {
      const orb = this.orbs[i];
      let d = 1.0;
      if (camUnitDir) {
        d = orb.dir.x * camUnitDir.x + orb.dir.y * camUnitDir.y + orb.dir.z * camUnitDir.z;
        if (d < beamMinDot) continue;
      }

      const bob = Math.sin(elapsedTime * 2.8 + orb.phase) * 0.16;
      const orbR = orb.groundR + ENERGY_ORB_RADIUS + 0.36 + bob;
      orb.worldX = orb.dir.x * orbR;
      orb.worldY = orb.dir.y * orbR;
      orb.worldZ = orb.dir.z * orbR;

      this._dir.set(orb.dir.x, orb.dir.y, orb.dir.z);
      this._pos.set(orb.worldX, orb.worldY, orb.worldZ);
      this._beamQuat.set(orb.beamQx, orb.beamQy, orb.beamQz, orb.beamQw);

      if (beamOrColorDirty) {
        this._mat4.compose(this._pos, this._beamQuat, this._scale);
        this._mat4.elements[12] = orb.baseX;
        this._mat4.elements[13] = orb.baseY;
        this._mat4.elements[14] = orb.baseZ;
        this.beamMesh.setMatrixAt(visIdx, this._mat4);

        if (colorArr) {
          colorArr[visIdx * 3 + 0] = this.orbBaseColors[i * 3 + 0];
          colorArr[visIdx * 3 + 1] = this.orbBaseColors[i * 3 + 1];
          colorArr[visIdx * 3 + 2] = this.orbBaseColors[i * 3 + 2];
        }
      }

      this._quat.copy(this._beamQuat);
      this._spin.setFromAxisAngle(this._dir, elapsedTime * 2.2 + orb.phase);
      this._quat.premultiply(this._spin);

      this._mat4.compose(this._pos, this._quat, this._scale);
      this.orbMesh.setMatrixAt(visIdx, this._mat4);

      if (!camUnitDir || d >= haloMinDot) {
        this._tilt.setFromAxisAngle(this._up, 0.55);
        this._quat.multiply(this._tilt);
        this._mat4.compose(this._pos, this._quat, this._scale);
        this.haloMesh.setMatrixAt(haloIdx, this._mat4);
        haloIdx++;
      }

      visIdx++;
    }

    this.orbMesh.count = visIdx;
    this.beamMesh.count = visIdx;
    this.haloMesh.count = haloIdx;
    if (visIdx > 0) {
      this.orbMesh.instanceMatrix.clearUpdateRanges();
      this.orbMesh.instanceMatrix.addUpdateRange(0, visIdx * 16);
      this.orbMesh.instanceMatrix.needsUpdate = true;
      if (beamOrColorDirty) {
        if (this.orbMesh.instanceColor) {
          this.orbMesh.instanceColor.clearUpdateRanges();
          this.orbMesh.instanceColor.addUpdateRange(0, visIdx * 3);
          this.orbMesh.instanceColor.needsUpdate = true;
        }
        this.beamMesh.instanceMatrix.clearUpdateRanges();
        this.beamMesh.instanceMatrix.addUpdateRange(0, visIdx * 16);
        this.beamMesh.instanceMatrix.needsUpdate = true;
      }
    }
    if (haloIdx > 0) {
      this.haloMesh.instanceMatrix.clearUpdateRanges();
      this.haloMesh.instanceMatrix.addUpdateRange(0, haloIdx * 16);
      this.haloMesh.instanceMatrix.needsUpdate = true;
    }
  }

  public tryCollectForBall(
    ballDir: Vec3,
    ballCenterRadius: number,
    ballRadius: number,
    colliderGrid: SpatialColliderGrid,
    emitSparks: boolean,
    outCollectedIndices?: number[],
    skipLocalRespawn = false,
    nowSec = 0,
  ): number {
    const bx = ballDir.x * ballCenterRadius;
    const by = ballDir.y * ballCenterRadius;
    const bz = ballDir.z * ballCenterRadius;
    const beamRadius = 0.45;
    const collectMargin = 0.25;
    const baseTouchDist = ballRadius + beamRadius + collectMargin;
    const baseTouchDistSq = baseTouchDist * baseTouchDist;
    const minRespawnDist = computeOrbMinRespawnDist(ballRadius);

    // Exact spherical-cone pre-filter: perpendicular dist to ray orb.dir is ballCenterRadius * sin(theta)
    const maxSin = (baseTouchDist + 0.5) / Math.max(1, ballCenterRadius);
    const useAngCull = maxSin < 0.98;
    const minDot = useAngCull ? Math.sqrt(Math.max(0, 1 - maxSin * maxSin)) : -1.0;

    let collected = 0;
    const processOrbIndex = (i: number): void => {
      const orb = this.orbs[i];
      if (skipLocalRespawn && orb.pendingUntil && nowSec < orb.pendingUntil) {
        return;
      }

      if (useAngCull) {
        const d = ballDir.x * orb.dir.x + ballDir.y * orb.dir.y + ballDir.z * orb.dir.z;
        if (d < minDot) return;
      }

      const wx = bx - orb.worldX;
      const wy = by - orb.worldY;
      const wz = bz - orb.worldZ;

      const t = wx * orb.dir.x + wy * orb.dir.y + wz * orb.dir.z;
      const tClamped = Math.max(0, Math.min(ORB_BEAM_HEIGHT, t));

      const cx = orb.worldX + orb.dir.x * tClamped;
      const cy = orb.worldY + orb.dir.y * tClamped;
      const cz = orb.worldZ + orb.dir.z * tClamped;

      const dx = bx - cx;
      const dy = by - cy;
      const dz = bz - cz;
      const distSq = dx * dx + dy * dy + dz * dz;

      let effectiveTouchSq = baseTouchDistSq;
      if (tClamped > ballRadius * 1.25) {
        const upperTouch = Math.min(ballRadius, 24) + beamRadius + collectMargin;
        effectiveTouchSq = upperTouch * upperTouch;
      }

      if (distSq <= effectiveTouchSq) {
        collected++;
        if (outCollectedIndices) {
          outCollectedIndices.push(i);
        }
        if (emitSparks) {
          this.emitBurstSparks(cx, cy, cz, orb.dir);
        }
        if (skipLocalRespawn) {
          orb.pendingUntil = nowSec + 0.45;
        } else {
          const newDir = this.findRandomOrbDir(ballDir, minRespawnDist, colliderGrid);
          const newGroundR = terrainRadiusAt(newDir.x, newDir.y, newDir.z);
          const newOrbR = newGroundR + ENERGY_ORB_RADIUS + 0.36;
          this._dir.set(newDir.x, newDir.y, newDir.z);
          this._beamQuat.setFromUnitVectors(this._up, this._dir);
          const nx = newDir.x * newOrbR;
          const ny = newDir.y * newOrbR;
          const nz = newDir.z * newOrbR;
          orb.dir = newDir;
          orb.groundR = newGroundR;
          orb.phase = this.rng() * Math.PI * 2;
          orb.worldX = nx;
          orb.worldY = ny;
          orb.worldZ = nz;
          orb.baseX = nx;
          orb.baseY = ny;
          orb.baseZ = nz;
          orb.beamQx = this._beamQuat.x;
          orb.beamQy = this._beamQuat.y;
          orb.beamQz = this._beamQuat.z;
          orb.beamQw = this._beamQuat.w;
          this.updateOrbBucket(i, newDir);
          this.orbsVisDirty = true;
        }
      }
    };

    const gridRing = Math.ceil((baseTouchDist + 2) / 86);
    if (gridRing <= 3) {
      const cx = this.quantizeOrbCoord(ballDir.x);
      const cy = this.quantizeOrbCoord(ballDir.y);
      const cz = this.quantizeOrbCoord(ballDir.z);
      const xMin = Math.max(0, cx - gridRing);
      const xMax = Math.min(this.orbGridDim - 1, cx + gridRing);
      const yMin = Math.max(0, cy - gridRing);
      const yMax = Math.min(this.orbGridDim - 1, cy + gridRing);
      const zMin = Math.max(0, cz - gridRing);
      const zMax = Math.min(this.orbGridDim - 1, cz + gridRing);

      for (let ix = xMin; ix <= xMax; ix++) {
        const ixBase = ix * this.orbGridDim;
        for (let iy = yMin; iy <= yMax; iy++) {
          const ixyBase = (ixBase + iy) * this.orbGridDim;
          for (let iz = zMin; iz <= zMax; iz++) {
            const list = this.orbBuckets[ixyBase + iz];
            for (let k = list.length - 1; k >= 0; k--) {
              const orbIdx = list[k];
              if (orbIdx !== undefined) processOrbIndex(orbIdx);
            }
          }
        }
      }
    } else {
      for (let i = 0; i < ENERGY_ORB_COUNT; i++) {
        processOrbIndex(i);
      }
    }
    return collected;
  }

  public stepVisuals(
    elapsedTime: number,
    dt: number,
    camUnitDir?: Vec3,
    camDistFromCenter?: number,
  ): void {
    this.beamMat.uniforms.uTime.value = elapsedTime;
    this.syncOrbTransforms(elapsedTime, camUnitDir, camDistFromCenter);

    let sparkDirty = false;
    for (let i = 0; i < MAX_ORB_SPARKS; i++) {
      const sp = this.sparks[i];
      if (!sp.active) continue;
      sparkDirty = true;
      sp.age += dt;
      if (sp.age >= sp.life) {
        sp.active = false;
        this._scale.set(0, 0, 0);
        this._mat4.compose(sp.pos, this._quat.identity(), this._scale);
        this.sparkMesh.setMatrixAt(i, this._mat4);
      } else {
        sp.pos.addScaledVector(sp.vel, dt);
        sp.vel.multiplyScalar(Math.exp(-3.0 * dt));
        const s = Math.sin((1 - sp.age / sp.life) * Math.PI * 0.5) * 1.4;
        this._scale.setScalar(s);
        this._mat4.compose(sp.pos, this._quat.identity(), this._scale);
        this.sparkMesh.setMatrixAt(i, this._mat4);
      }
    }
    if (sparkDirty) {
      this.sparkMesh.instanceMatrix.needsUpdate = true;
    }
  }

  public dispose(): void {
    this.orbGeo.dispose();
    this.orbMat.dispose();
    this.haloGeo.dispose();
    this.haloMat.dispose();
    this.beamGeo.dispose();
    this.beamMat.dispose();
    this.sparkGeo.dispose();
    this.sparkMat.dispose();
  }
}
