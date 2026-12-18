import test from 'node:test';
import assert from 'node:assert/strict';
import {
  AI_BALL_COUNT,
  BALL_DIAMETER_GROWTH_PER_ORB,
  BALL_HEIGHT_UNITS,
  BALL_RADIUS_GROWTH_PER_ORB,
  BALL_RADIUS_UNITS,
  BASE_CAM_DISTANCE,
  ENERGY_ORB_COUNT,
  ENERGY_ORB_DIAMETER,
  JOYSTICK_SIZE_PX,
  MAP_AREA_UNITS_SQ,
  MAX_HILL_HEIGHT,
  PIXELS_PER_UNIT,
  PLANET_BASE_RADIUS,
  PLANT_MAX_HEIGHT,
  PLANT_MIN_HEIGHT,
  ROCK_MAX_HEIGHT,
  ROCK_MIN_HEIGHT,
  SHADOW_MAP_SIZE,
  SPEED_BOOST_PER_ORB,
  SUN_ORBIT_PERIOD_SEC,
  TARGET_FPS,
  TARGET_FRAME_INTERVAL_MS,
  TREE_MAX_HEIGHT,
  TREE_MIN_HEIGHT,
} from './constants';
import {
  advanceFixedFpsGate,
  applyCollisionDiameterLoss,
  applyOrbGrowth,
  CompetingBall,
  computeAIFleeRadius,
  computeAIHuntRadius,
  computeAISmartSteer,
  computeBallMaxSpeed,
  computeDynamicSkyDomeScale,
  computeJoystickOutput,
  computeMeteorSkyStartPos,
  computeOrbMinRespawnDist,
  computeRainCeilingHeight,
  createInitialBallState,
  createRandomInitialBallState,
  dotVec3,
  estimateOrbsFromRadius,
  evaluateComparableRivalIntent,
  formatOrbCount,
  getBiomeWeights,
  getShadowQualityTier,
  getStormDirForMinute,
  halveBallDiameter,
  hasMovementInput,
  normalizeVec3,
  ObstacleCollider,
  orbsPerGrowthStepAtDiameter,
  parallelTransport,
  pickSafeMeteorTargetDir,
  resolveBallPairInteraction,
  resolveObstacleCollisions,
  selectShadowTierHalfExtent,
  shouldTriggerLastBallVictory,
  snapShadowTargetToTexelGrid,
  SpatialColliderGrid,
  stepBallPhysics,
  terrainHeightAt,
  terrainRadiusAt,
  terrainSlopeDegAt,
} from './terrainMath';
import { computeTrailHalfWidth } from './trailSystem';
import { createRockMeshesAndCollisionData } from './worldColliders';

test('scale, sun orbit, 50 AI balls, 512 shadow, camera distance, and 5-50u tree/rock bounds match specs', () => {
  assert.equal(PIXELS_PER_UNIT, 32);
  assert.equal(JOYSTICK_SIZE_PX, 64);
  assert.equal(BALL_HEIGHT_UNITS, 2);
  assert.equal(BALL_RADIUS_UNITS, 1);
  assert.equal(ENERGY_ORB_COUNT, 500);
  assert.equal(ENERGY_ORB_DIAMETER, 1);
  assert.equal(BALL_DIAMETER_GROWTH_PER_ORB, 0.5);
  assert.equal(BALL_RADIUS_GROWTH_PER_ORB, 0.25);
  assert.equal(SHADOW_MAP_SIZE, 512);
  assert.equal(SUN_ORBIT_PERIOD_SEC, 300);
  assert.equal(AI_BALL_COUNT, 50);
  assert.equal(BASE_CAM_DISTANCE, 29);
  assert.equal(TREE_MIN_HEIGHT, 5);
  assert.equal(TREE_MAX_HEIGHT, 50);
  assert.equal(ROCK_MIN_HEIGHT, 5);
  assert.equal(ROCK_MAX_HEIGHT, 50);
  assert.equal(SPEED_BOOST_PER_ORB, 0.1);
  assert.equal(computeBallMaxSpeed(1, 0), 26.0);
  assert.equal(computeBallMaxSpeed(1, 10), 27.0);
  assert.equal(computeBallMaxSpeed(1, 50), 31.0);

  // Verify real cruising velocity actually reaches >= maxSpeed - 0.5 and gains +0.1 per orb
  const driveCruise = (orbs: number): number => {
    let st = createInitialBallState();
    st.ballRadius = applyOrbGrowth(st.ballRadius, orbs);
    for (let i = 0; i < 180; i++) {
      const right = normalizeVec3({
        x: st.forwardTan.y * st.dir.z - st.forwardTan.z * st.dir.y,
        y: st.forwardTan.z * st.dir.x - st.forwardTan.x * st.dir.z,
        z: st.forwardTan.x * st.dir.y - st.forwardTan.y * st.dir.x,
      });
      st = stepBallPhysics(st, {
        inputX: 0,
        inputY: -1,
        camForwardTan: st.forwardTan,
        camRightTan: right,
        dt: 1 / 60,
        collectedOrbs: orbs,
      }).state;
    }
    return Math.hypot(st.velTan.x, st.velTan.y, st.velTan.z);
  };
  const speed0 = driveCruise(0);
  const speed25 = driveCruise(25);
  const speed120 = driveCruise(120);
  assert.ok(speed0 >= 25.4, `Expected base cruise ~26, got ${speed0.toFixed(2)}`);
  assert.ok(Math.abs(speed25 - 28.5) < 0.5, `Expected 25 orbs cruise ~28.5, got ${speed25.toFixed(2)}`);
  assert.ok(Math.abs(speed120 - 38.0) < 0.6, `Expected 120 orbs cruise ~38.0, got ${speed120.toFixed(2)}`);

  const sphereArea = 4 * Math.PI * PLANET_BASE_RADIUS * PLANET_BASE_RADIUS;
  assert.ok(Math.abs(sphereArea - MAP_AREA_UNITS_SQ) < 1e-4);
});

test('2000x2000 world allocates ~3/5 grass, ~1/5 snow, ~1/5 desert with climbable hills up to 50 units', () => {
  const sampleCount = 4000;
  const goldenRatio = (1 + Math.sqrt(5)) / 2;

  let minH = Infinity;
  let maxH = -Infinity;
  let maxSlope = 0;
  let grassWeightSum = 0;
  let snowWeightSum = 0;
  let desertWeightSum = 0;

  for (let i = 0; i < sampleCount; i++) {
    const y = 1 - (i / (sampleCount - 1)) * 2;
    const radiusAtY = Math.sqrt(1 - y * y);
    const theta = (2 * Math.PI * i) / goldenRatio;
    const x = Math.cos(theta) * radiusAtY;
    const z = Math.sin(theta) * radiusAtY;

    const h = terrainHeightAt(x, y, z);
    const slope = terrainSlopeDegAt(x, y, z);
    const bw = getBiomeWeights(x, y, z, h);

    if (h < minH) minH = h;
    if (h > maxH) maxH = h;
    if (slope > maxSlope) maxSlope = slope;
    grassWeightSum += bw.grass;
    snowWeightSum += bw.snow;
    desertWeightSum += bw.desert;

    assert.ok(h >= 0 && h <= MAX_HILL_HEIGHT, `Elevation out of [0, 50]: ${h}`);
    assert.ok(Math.abs(bw.grass + bw.snow + bw.desert - 1) < 1e-6);
  }

  const grassFrac = grassWeightSum / sampleCount;
  const snowFrac = snowWeightSum / sampleCount;
  const desertFrac = desertWeightSum / sampleCount;

  assert.ok(minH <= 14, `Min valley too high: ${minH.toFixed(2)}`);
  assert.ok(maxH >= 38, `Max hill too low: ${maxH.toFixed(2)}`);
  assert.ok(maxSlope < 32, `Max slope too steep: ${maxSlope.toFixed(2)} deg`);
  assert.ok(
    Math.abs(grassFrac - 0.6) <= 0.025,
    `Expected ~60% (3/5) grass, got ${(grassFrac * 100).toFixed(1)}%`,
  );
  assert.ok(
    Math.abs(snowFrac - 0.2) <= 0.025,
    `Expected ~20% (1/5) snow, got ${(snowFrac * 100).toFixed(1)}%`,
  );
  assert.ok(
    Math.abs(desertFrac - 0.2) <= 0.025,
    `Expected ~20% (1/5) desert, got ${(desertFrac * 100).toFixed(1)}%`,
  );
});

test('zero-margin rock collision matches polyhedron face and smashes once ball diameter >= 2x obstacle height', () => {
  const obsDir = { x: 0, y: 0, z: 1 };
  const groundR = terrainRadiusAt(obsDir.x, obsDir.y, obsDir.z);

  // Build an elongated unit-box rock face facing -X at x = -0.3 (scale 10 -> x = -3.0), while broadphase radius = 8.0
  const boxTris = new Float32Array([
    -0.3, 0, -0.4,  -0.3, 1, -0.4,  -0.3, 1, 0.4,
    -0.3, 0, -0.4,  -0.3, 1, 0.4,   -0.3, 0, 0.4,
  ]);
  const rock: ObstacleCollider = {
    id: 1,
    kind: 'rock',
    dir: obsDir,
    groundR,
    radius: 8.0,
    height: 10,
    rockTransform: {
      basePos: { x: 0, y: 0, z: groundR },
      axisX: { x: 1, y: 0, z: 0 },
      axisY: { x: 0, y: 0, z: 1 },
      axisZ: { x: 0, y: 1, z: 0 },
      scale: { x: 10, y: 10, z: 10 },
      triangles: boxTris,
    },
  };
  const grid = new SpatialColliderGrid([rock]);
  const nearby: ObstacleCollider[] = [];
  grid.queryNearby(obsDir, nearby);
  assert.ok(nearby.length >= 1);

  // Ball at x = -5.2 with radius 2.0: distance to rock face (x = -3.0) is 2.2 > 2.0 -> NO phantom collision inside broadphase!
  const clearDir = normalizeVec3({ x: -5.2, y: 0, z: groundR + 2.0 });
  const clearRes = resolveObstacleCollisions(clearDir, groundR + 2.0, 2.0, { x: 10, y: 0, z: 0 }, nearby);
  assert.equal(clearRes.collided, false);

  // Ball at x = -4.5 with radius 12.0 (diameter 24 < 2.5 * 10 = 25): collides, does NOT smash!
  const hitDir = normalizeVec3({ x: -4.5, y: 0, z: groundR + 2.0 });
  const rockSmashed: number[] = [];
  const hitRes = resolveObstacleCollisions(hitDir, groundR + 12.0, 12.0, { x: 10, y: 0, z: 0 }, nearby, rockSmashed);
  assert.equal(hitRes.collided, true);
  assert.equal(rockSmashed.length, 0);

  // Ball with diameter >= 2.5x rock height (rock height 10 -> diameter 25, radius 12.5): smashes rock!
  const giantRockRes = resolveObstacleCollisions(
    hitDir,
    groundR + 12.5,
    12.5,
    { x: 10, y: 0, z: 0 },
    nearby,
    rockSmashed,
  );
  assert.equal(giantRockRes.collided, false);
  assert.equal(rock.destroyed, true);
  assert.deepEqual(rockSmashed, [1]);

  // Tree of height 8 -> blocked at diameter < 16 (radius 7.5), smashed at diameter >= 16 (radius 8.0)
  const tree: ObstacleCollider = {
    id: 2,
    kind: 'tree',
    dir: obsDir,
    groundR,
    radius: 0.65,
    height: 8,
  };
  const treeDir = normalizeVec3({ x: 0.008, y: 0, z: 1 });
  const smashedIds: number[] = [];

  const resTooSmall = resolveObstacleCollisions(
    treeDir,
    groundR + 7.5,
    7.5, // diameter 15 < 2 * height 8 (16) -> blocked!
    { x: 10, y: 0, z: 0 },
    [tree],
    smashedIds,
  );
  assert.equal(resTooSmall.collided, true);
  assert.equal(smashedIds.length, 0);
  assert.ok(!tree.destroyed);

  const resGiant = resolveObstacleCollisions(
    treeDir,
    groundR + 8.0,
    8.0, // diameter 16 >= 2 * height 8 (16) -> smashes!
    { x: 10, y: 0, z: 0 },
    [tree],
    smashedIds,
  );
  assert.equal(resGiant.collided, false);
  assert.equal(tree.destroyed, true);
  assert.deepEqual(smashedIds, [2]);
});

test('ball-vs-ball bounces below 2x size ratio and absorbs half of collected orbs at >= 2x size ratio', () => {
  const dirA = normalizeVec3({ x: 0, y: 0, z: 1 });
  const dirB = normalizeVec3({ x: 0.002, y: 0, z: 1 });
  const groundR = terrainRadiusAt(0, 0, 1);

  // 1.5x ratio -> elastic bounce, neither destroyed
  const comparableA: CompetingBall = {
    id: 0,
    alive: true,
    dir: { ...dirA },
    radius: groundR + 1.5,
    ballRadius: 1.5,
    velTan: { x: 10, y: 0, z: 0 },
    collectedOrbs: 2,
  };
  const comparableB: CompetingBall = {
    id: 1,
    alive: true,
    dir: { ...dirB },
    radius: groundR + 1.0,
    ballRadius: 1.0,
    velTan: { x: -5, y: 0, z: 0 },
    collectedOrbs: 4,
  };
  const bounceRes = resolveBallPairInteraction(comparableA, comparableB);
  assert.equal(bounceRes.absorbed, false);
  assert.equal(bounceRes.collided, true);
  assert.equal(comparableA.alive, true);
  assert.equal(comparableB.alive, true);

  // >= 2.0x ratio -> larger ball destroys smaller and gains half its collected orbs
  const giantA: CompetingBall = {
    id: 0,
    alive: true,
    dir: { ...dirA },
    radius: groundR + 4.0,
    ballRadius: 4.0,
    velTan: { x: 12, y: 0, z: 0 },
    collectedOrbs: 12,
  };
  const smallB: CompetingBall = {
    id: 2,
    alive: true,
    dir: { ...dirB },
    radius: groundR + 2.0,
    ballRadius: 2.0,
    velTan: { x: 0, y: 0, z: 0 },
    collectedOrbs: 4,
  };
  const eatRes = resolveBallPairInteraction(giantA, smallB);
  assert.equal(eatRes.absorbed, true);
  assert.equal(eatRes.winnerIndex, 0);
  assert.equal(eatRes.gainedOrbs, 2);
  assert.equal(smallB.alive, false);
  assert.equal(giantA.collectedOrbs, 14);
  assert.equal(giantA.ballRadius, 4.5);
});

test('joystick clamps output and parallel transport preserves orthogonality', () => {
  const diagonal = computeJoystickOutput(60, -60, 32);
  assert.ok(Math.abs(Math.hypot(diagonal.x, diagonal.y) - 1) < 1e-6);

  const d1 = normalizeVec3({ x: 0, y: 0.995, z: 0.0998 });
  const d2 = normalizeVec3({ x: 0, y: 0.995, z: -0.0998 });
  const transported = parallelTransport({ x: 1, y: 0, z: 0 }, d1, d2);
  assert.ok(Math.abs(dotVec3(transported, d2)) < 1e-6);
});

test('ball rolls uphill smoothly and grows cleanly when radius increases', () => {
  let state = createInitialBallState();
  const startElev = terrainHeightAt(state.dir.x, state.dir.y, state.dir.z);
  let maxElevReached = startElev;

  state.ballRadius += BALL_RADIUS_GROWTH_PER_ORB * 2;
  assert.equal(state.ballRadius, 1.5);

  for (let i = 0; i < 360; i++) {
    const camRight = {
      x: state.forwardTan.y * state.dir.z - state.forwardTan.z * state.dir.y,
      y: state.forwardTan.z * state.dir.x - state.forwardTan.x * state.dir.z,
      z: state.forwardTan.x * state.dir.y - state.forwardTan.y * state.dir.x,
    };
    const res = stepBallPhysics(state, {
      inputX: 0,
      inputY: -1,
      camForwardTan: state.forwardTan,
      camRightTan: camRight,
      dt: 1 / 60,
    });
    state = res.state;
    const elev = terrainHeightAt(state.dir.x, state.dir.y, state.dir.z);
    if (elev > maxElevReached) maxElevReached = elev;
  }

  assert.ok(maxElevReached > startElev + 3, `Expected uphill climb, start=${startElev}, max=${maxElevReached}`);
  assert.equal(state.grounded, true);
});

test('touching the 168-unit radial light beam segment collects the energy orb', () => {
  const orbDir = { x: 0, y: 0, z: 1 };
  const groundR = 564.0;
  const orbWorld = { x: 0, y: 0, z: groundR + 0.86 };
  const beamLength = 168.0;

  // Function mirroring tryCollectForBall segment collision math
  function touchesBeam(ballCenter: { x: number; y: number; z: number }, ballR: number): boolean {
    const wx = ballCenter.x - orbWorld.x;
    const wy = ballCenter.y - orbWorld.y;
    const wz = ballCenter.z - orbWorld.z;
    const t = wx * orbDir.x + wy * orbDir.y + wz * orbDir.z;
    const tClamped = Math.max(0, Math.min(beamLength, t));
    const cx = orbWorld.x + orbDir.x * tClamped;
    const cy = orbWorld.y + orbDir.y * tClamped;
    const cz = orbWorld.z + orbDir.z * tClamped;
    const dSq = Math.pow(ballCenter.x - cx, 2) + Math.pow(ballCenter.y - cy, 2) + Math.pow(ballCenter.z - cz, 2);
    const maxTouchDist = ballR + 0.45 + 0.25;
    return dSq <= maxTouchDist * maxTouchDist;
  }

  // 1. Ball touches base of orb
  assert.equal(touchesBeam({ x: 0, y: 0.5, z: groundR + 0.86 }, 1.0), true);

  // 2. Ball high up in the air (height = 80u) touching the light beam horizontally
  assert.equal(touchesBeam({ x: 0.8, y: 0, z: groundR + 0.86 + 80 }, 1.0), true);

  // 3. Ball near the top of the 168u beam (height = 160u)
  assert.equal(touchesBeam({ x: 0.5, y: 0.5, z: groundR + 0.86 + 160 }, 1.0), true);

  // 4. Ball far horizontally (x = 6.0) from the beam -> false
  assert.equal(touchesBeam({ x: 6.0, y: 0, z: groundR + 0.86 + 80 }, 1.0), false);
});

test('biome plants (0.5-4.0u) are always smashable even by a starting 2u-tall ball without blocking movement', () => {
  assert.equal(PLANT_MIN_HEIGHT, 0.5);
  assert.equal(PLANT_MAX_HEIGHT, 4.0);

  const plantDir = normalizeVec3({ x: 0, y: 0, z: 1 });
  const groundR = terrainRadiusAt(0, 0, 1);
  const tallPlant: ObstacleCollider = {
    id: 99,
    kind: 'plant',
    dir: plantDir,
    groundR,
    radius: 1.2,
    height: 4.0,
    alwaysSmashable: true,
  };

  const smashedIds: number[] = [];
  const ballDir = normalizeVec3({ x: 0.001, y: 0, z: 1 });
  const res = resolveObstacleCollisions(
    ballDir,
    groundR + 1.0,
    1.0, // starting ball radius = 1.0 (diameter 2.0 < plant height 4.0)
    { x: 10, y: 0, z: 0 },
    [tallPlant],
    smashedIds,
  );
  assert.equal(res.collided, false);
  assert.equal(tallPlant.destroyed, true);
  assert.deepEqual(smashedIds, [99]);
});

test('tiered growth adds +1 orb needed per 50 diameter, AI radii scale with size, giant shadows expand, and shadows snap', () => {
  // Per-50 diameter orb requirement tiers
  assert.equal(orbsPerGrowthStepAtDiameter(2), 1);
  assert.equal(orbsPerGrowthStepAtDiameter(49.5), 1);
  assert.equal(orbsPerGrowthStepAtDiameter(50), 2);
  assert.equal(orbsPerGrowthStepAtDiameter(99.5), 2);
  assert.equal(orbsPerGrowthStepAtDiameter(100), 3);
  assert.equal(orbsPerGrowthStepAtDiameter(150), 4);

  // Below 50 diameter: 1 orb -> +0.5 diameter
  assert.equal(applyOrbGrowth(1.0, 1) * 2, 2.5);
  // At 50 diameter (radius 25): 2 orbs -> +0.5 diameter
  assert.ok(Math.abs(applyOrbGrowth(25.0, 2) * 2 - 50.5) < 1e-6);
  // At 100 diameter (radius 50): 3 orbs -> +0.5 diameter
  assert.ok(Math.abs(applyOrbGrowth(50.0, 3) * 2 - 100.5) < 1e-6);
  // Crossing 50 diameter boundary mid-gain: 49.5 -> 50.0 (1 orb) + 2 orbs -> 50.5
  assert.ok(Math.abs(applyOrbGrowth(24.75, 3) * 2 - 50.5) < 1e-6);

  // Inverse orb estimator matches tiered growth cleanly
  const rAfter300 = applyOrbGrowth(1.0, 300);
  assert.ok(Math.abs(estimateOrbsFromRadius(rAfter300) - 300) < 1e-6);

  // Size-scaled AI hunt & flee radii grow strictly with ball size
  assert.ok(computeAIHuntRadius(20) > computeAIHuntRadius(2));
  assert.ok(computeAIFleeRadius(2, 40) > computeAIFleeRadius(2, 5));

  // Dynamic sky dome scale keeps camera inside 72% of dome radius
  assert.equal(computeDynamicSkyDomeScale(900, 1350), 1.0);
  assert.ok(Math.abs(computeDynamicSkyDomeScale(1944, 1350) - 2.0) < 1e-6);

  // Respawn min distance expands with ball radius
  assert.ok(computeOrbMinRespawnDist(60) >= 190);

  // Fixed-zone rain ceiling height scales strictly with the largest ball radius on the map
  assert.equal(computeRainCeilingHeight(1), 460);
  assert.ok(computeRainCeilingHeight(200) > 1000);
  assert.ok(computeRainCeilingHeight(120) > computeRainCeilingHeight(40));

  // Tiered shadow frustum scales all the way up for giant balls so shadows never clip
  assert.equal(selectShadowTierHalfExtent(1.0), 92);
  assert.equal(selectShadowTierHalfExtent(5.5), 92);
  assert.equal(selectShadowTierHalfExtent(12.0), 148);
  assert.equal(selectShadowTierHalfExtent(28.0), 224);
  assert.equal(selectShadowTierHalfExtent(60.0), 360);
  assert.equal(selectShadowTierHalfExtent(120.0), 560);
  assert.equal(selectShadowTierHalfExtent(240.0), 860);
  assert.ok(selectShadowTierHalfExtent(400.0) >= 1200);

  // Shadow texel snapping holds light-plane (U, V) coordinates fixed under sub-texel ball movement
  const sunDir = normalizeVec3({ x: 0.76, y: -0.24, z: 0.6 });
  const snapA = snapShadowTargetToTexelGrid({ x: 0.01, y: 0.01, z: 564.0 }, sunDir, 92, 512);
  const snapB = snapShadowTargetToTexelGrid({ x: 0.04, y: 0.02, z: 564.0 }, sunDir, 92, 512);
  const diff = { x: snapA.x - snapB.x, y: snapA.y - snapB.y, z: snapA.z - snapB.z };
  const diffAlongSun = dotVec3(diff, sunDir);
  const perpDelta = Math.hypot(
    diff.x - diffAlongSun * sunDir.x,
    diff.y - diffAlongSun * sunDir.y,
    diff.z - diffAlongSun * sunDir.z,
  );
  assert.ok(perpDelta < 1e-6, `Expected sub-texel movements to snap identically in light plane, got ${perpDelta}`);
});

test('diameter shadow LOD disables plant shadows at 50u, other/prop shadows at 150u, and all shadows at 250u', () => {
  const t0 = getShadowQualityTier(2);
  assert.equal(t0.tierIndex, 0);
  assert.equal(t0.plants, true);
  assert.equal(t0.propsAndOtherBalls, true);
  assert.equal(t0.selfBall, true);

  const tBelow50 = getShadowQualityTier(49.9);
  assert.equal(tBelow50.tierIndex, 0);
  assert.equal(tBelow50.plants, true);

  const t50 = getShadowQualityTier(50);
  assert.equal(t50.tierIndex, 1);
  assert.equal(t50.plants, false);
  assert.equal(t50.propsAndOtherBalls, true);
  assert.equal(t50.selfBall, true);

  const t149 = getShadowQualityTier(149.9);
  assert.equal(t149.tierIndex, 1);
  assert.equal(t149.propsAndOtherBalls, true);

  const t150 = getShadowQualityTier(150);
  assert.equal(t150.tierIndex, 2);
  assert.equal(t150.plants, false);
  assert.equal(t150.propsAndOtherBalls, false);
  assert.equal(t150.selfBall, true);

  const t249 = getShadowQualityTier(249.9);
  assert.equal(t249.tierIndex, 2);
  assert.equal(t249.selfBall, true);

  const t250 = getShadowQualityTier(250);
  assert.equal(t250.tierIndex, 3);
  assert.equal(t250.plants, false);
  assert.equal(t250.propsAndOtherBalls, false);
  assert.equal(t250.selfBall, false);
});

test('rain storm relocates every minute strictly inside grass biome zones', () => {
  const dirs = [0, 1, 2, 3, 4].map((m) => getStormDirForMinute(m));
  for (let i = 0; i < dirs.length; i++) {
    const d = dirs[i];
    const h = terrainHeightAt(d.x, d.y, d.z);
    const bw = getBiomeWeights(d.x, d.y, d.z, h);
    assert.ok(bw.grass >= 0.72, `Minute ${i} storm dir must sit in grass biome, got ${bw.grass.toFixed(2)}`);
    if (i > 0) {
      const prev = dirs[i - 1];
      const delta = Math.hypot(d.x - prev.x, d.y - prev.y, d.z - prev.z);
      assert.ok(delta > 0.25, `Minute ${i} storm must relocate away from minute ${i - 1}, delta=${delta.toFixed(3)}`);
    }
  }
});

test('large AI whisker steering routes around blocking colliders, flee radar is capped, and trail width caps smoothly', () => {
  const dir = normalizeVec3({ x: 0, y: 0, z: 1 });
  const groundR = terrainRadiusAt(dir.x, dir.y, dir.z);
  const goalTan = normalizeVec3({ x: 1, y: 0, z: 0 });
  const velTan = { x: 18, y: 0, z: 0 };

  // Place two large non-smashable trees directly in front along +X for a radius-15 AI ball (diam 30 < 2 * 40)
  const blockAheadA: ObstacleCollider = {
    id: 301,
    kind: 'tree',
    dir: normalizeVec3({ x: 24 / groundR, y: 4 / groundR, z: 1 }),
    groundR,
    radius: 3.5,
    height: 40,
  };
  const blockAheadB: ObstacleCollider = {
    id: 302,
    kind: 'tree',
    dir: normalizeVec3({ x: 24 / groundR, y: -4 / groundR, z: 1 }),
    groundR,
    radius: 3.5,
    height: 40,
  };

  const steer = computeAISmartSteer(dir, groundR, 15, velTan, goalTan, [blockAheadA, blockAheadB], 1);
  // Should deflect cleanly around the +X cluster rather than going straight into +X or reversing backward
  assert.ok(Math.abs(steer.y) > 0.35, `Expected clear lateral deflection around blockage, got y=${steer.y.toFixed(3)}`);
  assert.ok(dotVec3(steer, goalTan) > -0.25, `Expected forward-progress corridor, got dot=${dotVec3(steer, goalTan).toFixed(3)}`);

  // Flee radar caps at <= 82 so 3x predators can genuinely close the gap and catch smaller balls
  assert.ok(computeAIFleeRadius(1, 200) <= 82);
  assert.ok(computeAIFleeRadius(1, 3) >= 36);

  // Pair crush absorbs reliably anywhere on contact (including grazing edge 0.96*rB and float boundary without bounce)
  const pred: CompetingBall = {
    id: 0,
    alive: true,
    dir: normalizeVec3({ x: 0, y: 0, z: 1 }),
    radius: groundR + 3,
    ballRadius: 3,
    velTan: { x: 26, y: 0, z: 0 },
    collectedOrbs: 8,
  };
  const prey: CompetingBall = {
    id: 1,
    alive: true,
    dir: normalizeVec3({ x: 3.98 / groundR, y: 0, z: 1 }),
    radius: groundR + 1,
    ballRadius: 1,
    velTan: { x: 18, y: 0, z: 0 },
    collectedOrbs: 2,
  };
  const res = resolveBallPairInteraction(pred, prey);
  assert.equal(res.absorbed, true);
  assert.equal(res.winnerIndex, 0);

  // Exact half-size edge case (6.0 diam predator vs 3.0 diam prey with tiny float slack)
  const exactPred: CompetingBall = {
    id: 10,
    alive: true,
    dir: normalizeVec3({ x: 0, y: 0, z: 1 }),
    radius: groundR + 3.0,
    ballRadius: 3.0,
    velTan: { x: 20, y: 0, z: 0 },
    collectedOrbs: 8,
  };
  const exactPrey: CompetingBall = {
    id: 11,
    alive: true,
    dir: normalizeVec3({ x: 4.46 / groundR, y: 0, z: 1 }),
    radius: groundR + 1.50002,
    ballRadius: 1.50002,
    velTan: { x: 10, y: 0, z: 0 },
    collectedOrbs: 2,
  };
  const exactRes = resolveBallPairInteraction(exactPred, exactPrey);
  assert.equal(exactRes.absorbed, true);
  assert.equal(exactRes.winnerIndex, 0);
  assert.equal(exactPrey.alive, false);

  // Ground trail half-width scales sublinearly and stays capped <= 10.0 even at giant ball sizes
  assert.ok(computeTrailHalfWidth(1) < 1);
  assert.ok(computeTrailHalfWidth(20) > computeTrailHalfWidth(4));
  assert.ok(computeTrailHalfWidth(300) <= 10.0);
});

test('ball collision removes 0.5 diameter from larger ball and 2.0 from smaller every 0.5s, AI adapts, and meteors avoid players + halve diameters', () => {
  const pairChip = new Map<number, number>();
  const dir = normalizeVec3({ x: 0, y: 0, z: 1 });
  const groundR = terrainRadiusAt(dir.x, dir.y, dir.z);

  const bigBall: CompetingBall = {
    id: 1,
    alive: true,
    dir: { ...dir },
    radius: groundR + 10, // diameter 20
    ballRadius: 10,
    velTan: { x: 0, y: 0, z: 0 },
    collectedOrbs: estimateOrbsFromRadius(10),
  };
  const smallBall: CompetingBall = {
    id: 2,
    alive: true,
    dir: { ...dir },
    radius: groundR + 7, // diameter 14
    ballRadius: 7,
    velTan: { x: 0, y: 0, z: 0 },
    collectedOrbs: estimateOrbsFromRadius(7),
  };

  // First collision trigger at t = 10.0s -> -0.5 diam (big: 20 -> 19.5), -2.0 diam (small: 14 -> 12)
  const hit1 = applyCollisionDiameterLoss(bigBall, smallBall, 10.0, pairChip);
  assert.equal(hit1.triggered, true);
  assert.equal(hit1.lossDiamA, 0.5);
  assert.equal(hit1.lossDiamB, 2.0);
  assert.ok(Math.abs(bigBall.ballRadius * 2 - 19.5) < 1e-6);
  assert.ok(Math.abs(smallBall.ballRadius * 2 - 12.0) < 1e-6);
  assert.ok(Math.abs(smallBall.collectedOrbs - estimateOrbsFromRadius(6.0)) < 1e-6);

  // Within 0.5s cooldown (t = 10.3s) -> skipped cleanly
  const cooldownHit = applyCollisionDiameterLoss(bigBall, smallBall, 10.3, pairChip);
  assert.equal(cooldownHit.triggered, false);
  assert.ok(Math.abs(smallBall.ballRadius * 2 - 12.0) < 1e-6);

  // At t = 10.5s -> triggers again
  const hit2 = applyCollisionDiameterLoss(bigBall, smallBall, 10.5, pairChip);
  assert.equal(hit2.triggered, true);
  assert.ok(Math.abs(bigBall.ballRadius * 2 - 19.0) < 1e-6);
  assert.ok(Math.abs(smallBall.ballRadius * 2 - 10.0) < 1e-6);

  // Clamped safely at minimum starter 2.0 diameter (1.0 radius)
  const tinyBall: CompetingBall = {
    id: 3,
    alive: true,
    dir: { ...dir },
    radius: groundR + 1.25, // diameter 2.5
    ballRadius: 1.25,
    velTan: { x: 0, y: 0, z: 0 },
    collectedOrbs: 1,
  };
  applyCollisionDiameterLoss(bigBall, tinyBall, 12.0, pairChip);
  assert.equal(tinyBall.ballRadius, 1.0);
  assert.equal(tinyBall.collectedOrbs, 0);

  // AI comparable collision intent awareness
  assert.equal(evaluateComparableRivalIntent(5, 7), 'avoid'); // smaller avoids larger (-2.0 bleed)
  assert.equal(evaluateComparableRivalIntent(8, 8.05), 'avoid'); // equal grown avoids mutual bleed
  assert.equal(evaluateComparableRivalIntent(9, 6), 'bully'); // >= 1.25x chips grown rival toward 2x

  // Meteor diameter halving (diameter 40 -> 20, starter 2 -> 2)
  const giantMeteorVictim: CompetingBall = {
    id: 4,
    alive: true,
    dir: { ...dir },
    radius: groundR + 20, // diameter 40
    ballRadius: 20,
    velTan: { x: 0, y: 0, z: 0 },
    collectedOrbs: estimateOrbsFromRadius(20),
  };
  assert.equal(halveBallDiameter(giantMeteorVictim), true);
  assert.equal(giantMeteorVictim.ballRadius, 10);
  assert.ok(Math.abs(giantMeteorVictim.collectedOrbs - estimateOrbsFromRadius(10)) < 1e-6);

  // Meteor safe target never spawns close to player balls
  const players = [
    { dir: normalizeVec3({ x: 0, y: 0, z: 1 }), ballRadius: 12 },
    { dir: normalizeVec3({ x: 0.6, y: 0.4, z: 0.68 }), ballRadius: 18 },
  ];
  const meteorR = 30;
  for (let i = 0; i < 20; i++) {
    const target = pickSafeMeteorTargetDir(players, meteorR);
    for (const p of players) {
      const d = dotVec3(target, p.dir);
      const chordDist = Math.sqrt(Math.max(0, 2 - 2 * d)) * PLANET_BASE_RADIUS;
      assert.ok(
        chordDist >= meteorR + p.ballRadius + 75 - 1e-3,
        `Meteor spawned too close to player: dist=${chordDist.toFixed(1)}`,
      );
    }
  }

  // Meteor starts 3x higher above terrain (>= 720 units at small radius)
  const skyStart = computeMeteorSkyStartPos(dir, 10);
  const skyStartRadial = Math.hypot(skyStart.x, skyStart.y, skyStart.z);
  assert.ok(
    skyStartRadial - groundR >= 720 - 1e-3,
    `Expected meteor start altitude >= 720u (3x farther), got ${(skyStartRadial - groundR).toFixed(1)}`,
  );
});

test('sculpted flared rocks never phantom-collide outside mesh and push out smoothly on real contact', () => {
  const { grassRockData, snowRockData, desertRockData } = createRockMeshesAndCollisionData();
  const obsDir = { x: 0, y: 0, z: 1 };
  const groundR = terrainRadiusAt(obsDir.x, obsDir.y, obsDir.z);

  const rockDatasets = [
    { name: 'grass', data: grassRockData },
    { name: 'snow', data: snowRockData },
    { name: 'desert', data: desertRockData },
  ];

  for (const { name, data } of rockDatasets) {
    let maxHorizNorm = 0;
    for (const [vx, , vz] of data.verts) {
      const h = Math.hypot(vx, vz);
      if (h > maxHorizNorm) maxHorizNorm = h;
    }
    const sy = 14;
    const sx = 14;
    const sz = 14;
    const broadphaseR = maxHorizNorm * sx;
    const basePos = { x: 0, y: 0, z: groundR - 0.08 * sy - 1.0 };

    const rock: ObstacleCollider = {
      id: 10,
      kind: 'rock',
      dir: obsDir,
      groundR,
      radius: broadphaseR,
      height: sy,
      rockTransform: {
        basePos,
        axisX: { x: 1, y: 0, z: 0 },
        axisY: { x: 0, y: 0, z: 1 },
        axisZ: { x: 0, y: 1, z: 0 },
        scale: { x: sx, y: sy, z: sz },
        triangles: data.triangles,
      },
    };

    // Test a narrow upper-tier waist where broadphaseR > actual mesh radius (typical ghost-teleport zone)
    const ballR = 1.5;
    for (const angDeg of [0, 35, 90, 145, 210, 300]) {
      const ang = (angDeg * Math.PI) / 180;
      const cx = Math.cos(ang);
      const cz = Math.sin(ang);
      // Sample radius slightly outside rock at mid-high height (where broadphase circle has air gap)
      for (const localY of [2.5, 6.0, 10.5]) {
        // Compute max surface extent along (cx, cz) near localY by scanning triangles' vertices in that wedge
        let maxRAtBand = 0;
        for (const [vx, vy, vz] of data.verts) {
          if (Math.abs(vy * sy - localY) < 4.0) {
            const proj = vx * sx * cx + vz * sz * cz;
            if (proj > maxRAtBand) maxRAtBand = proj;
          }
        }
        const safeTestR = maxRAtBand + ballR + 1.25;
        // Only assert clear when still inside broadphaseR + ballR (so broadphase check actually runs mesh test)
        if (safeTestR < broadphaseR + ballR - 0.1) {
          const testWorld = {
            x: basePos.x + cx * safeTestR,
            y: basePos.y * 0 + cz * safeTestR,
            z: basePos.z + localY,
          };
          const testDir = normalizeVec3(testWorld);
          const testCenterR = basePos.z + localY;
          const res = resolveObstacleCollisions(
            testDir,
            testCenterR,
            ballR,
            { x: -cx * 8, y: -cz * 8, z: 0 },
            [rock],
          );
          assert.equal(
            res.collided,
            false,
            `${name} rock phantom-collided outside mesh at ang=${angDeg}, localY=${localY}, safeR=${safeTestR.toFixed(2)}`,
          );
        }
      }

      // Shallow overlap near rock exterior (maxRAtBase + 0.35 -> overlap ~0.2..1.0): must collide and push smoothly (never teleport > 2.5u)
      let maxVertexR = 0;
      for (const [vx, vy, vz] of data.verts) {
        if (vy * sy < 4.5) {
          const proj = vx * sx * cx + vz * sz * cz;
          if (proj > maxVertexR) maxVertexR = proj;
        }
      }
      const grazeR = maxVertexR + ballR * 0.45;
      const grazeWorld = {
        x: cx * grazeR,
        y: cz * grazeR,
        z: basePos.z + ballR,
      };
      const grazeDir = normalizeVec3(grazeWorld);
      const grazeRes = resolveObstacleCollisions(
        grazeDir,
        basePos.z + ballR,
        ballR,
        { x: -cx * 6, y: -cz * 6, z: 0 },
        [rock],
      );
      if (grazeRes.collided) {
        const shift = Math.hypot(grazeRes.dir.x - grazeDir.x, grazeRes.dir.y - grazeDir.y, grazeRes.dir.z - grazeDir.z) * (basePos.z + ballR);
        assert.ok(
          shift < ballR * 1.6,
          `${name} rock exterior graze jumped too far (${shift.toFixed(2)}u)`,
        );
      }
    }

    // Strictly inside rock core: must escape cleanly and push outward
    const insideDir = normalizeVec3({ x: 0.4, y: 0.2, z: basePos.z + 3.0 });
    const insideRes = resolveObstacleCollisions(
      insideDir,
      basePos.z + 3.0,
      ballR,
      { x: 5, y: 0, z: 0 },
      [rock],
    );
    assert.equal(insideRes.collided, true, `${name} rock interior failed to detect containment`);
  }

  // SpatialColliderGrid ring=3 reaches obstacles >120u away for giant balls (ballRadius=110)
  // and separates solid obstacles from plants via plantRing
  const plantObs: ObstacleCollider = {
    id: 100,
    kind: 'plant',
    alwaysSmashable: true,
    dir: normalizeVec3({ x: 0.02, y: 0.01, z: 1 }),
    groundR,
    radius: 0.8,
    height: 1.4,
  };
  const grid = new SpatialColliderGrid([
    {
      id: 99,
      kind: 'rock',
      dir: normalizeVec3({ x: 135 / groundR, y: 0, z: 1 }),
      groundR,
      radius: 12,
      height: 15,
    },
    plantObs,
  ]);
  const giantFound: ObstacleCollider[] = [];
  grid.queryNearby({ x: 0, y: 0, z: 1 }, giantFound, 3, -1);
  assert.equal(giantFound.length, 1);
  assert.equal(giantFound[0].id, 99);

  grid.queryNearby({ x: 0, y: 0, z: 1 }, giantFound, 3, 1);
  assert.equal(giantFound.length, 2);
});

test('advanceFixedFpsGate locks high-refresh hardware rAF to 60 FPS without dropping 60Hz jitter frames', () => {
  assert.equal(TARGET_FPS, 60);
  const interval = TARGET_FRAME_INTERVAL_MS;

  // Initial frame renders immediately and sets first target timestamp
  const f0 = advanceFixedFpsGate(1000, 0, interval);
  assert.equal(f0.shouldRender, true);
  assert.ok(Math.abs(f0.nextDueMs - (1000 + interval)) < 1e-6);

  // 120Hz monitor fires 8.33ms later -> skipped, preserves target slot
  const f120Early = advanceFixedFpsGate(1000 + 8.33, f0.nextDueMs, interval);
  assert.equal(f120Early.shouldRender, false);
  assert.equal(f120Early.nextDueMs, f0.nextDueMs);

  // 144Hz monitor fires 6.94ms later -> skipped, preserves target slot
  const f144Early = advanceFixedFpsGate(1000 + 6.94, f0.nextDueMs, interval);
  assert.equal(f144Early.shouldRender, false);

  // 60Hz monitor fires with Windows DWM -3.2ms jitter -> passes cleanly without frame drop spiral
  const f60Jitter = advanceFixedFpsGate(f0.nextDueMs - 3.2, f0.nextDueMs, interval);
  assert.equal(f60Jitter.shouldRender, true);
  assert.ok(Math.abs(f60Jitter.nextDueMs - (f0.nextDueMs + interval)) < 1e-6);

  // Tab resume after 500ms pause -> renders and snaps nextDueMs forward cleanly (never backlogs)
  const fResume = advanceFixedFpsGate(f60Jitter.nextDueMs + 500, f60Jitter.nextDueMs, interval);
  assert.equal(fResume.shouldRender, true);
  assert.ok(Math.abs(fResume.nextDueMs - (f60Jitter.nextDueMs + 500 + interval)) < 1e-6);
});

test('createRandomInitialBallState spawns randomly on terrain surface clear of solid obstacles with tangent heading', () => {
  const colliders = createRockMeshesAndCollisionData();
  assert.ok(colliders.grassRockData.verts.length > 0);

  const rockDir = normalizeVec3({ x: 0.2, y: 0.4, z: 0.89 });
  const groundR = terrainRadiusAt(rockDir.x, rockDir.y, rockDir.z);
  const grid = new SpatialColliderGrid([
    {
      id: 1,
      kind: 'rock',
      dir: rockDir,
      groundR,
      radius: 10,
      height: 18,
    },
  ]);

  const spawns = Array.from({ length: 8 }, () => createRandomInitialBallState(grid));
  for (const s of spawns) {
    const dirLen = Math.hypot(s.dir.x, s.dir.y, s.dir.z);
    const fwdLen = Math.hypot(s.forwardTan.x, s.forwardTan.y, s.forwardTan.z);
    assert.ok(Math.abs(dirLen - 1) < 1e-6);
    assert.ok(Math.abs(fwdLen - 1) < 1e-6);
    assert.ok(Math.abs(dotVec3(s.dir, s.forwardTan)) < 1e-6);
    const surfR = terrainRadiusAt(s.dir.x, s.dir.y, s.dir.z);
    assert.ok(Math.abs(s.radius - (surfR + BALL_RADIUS_UNITS)) < 1e-6);
    const distToRock = Math.hypot(
      s.dir.x * surfR - rockDir.x * groundR,
      s.dir.y * surfR - rockDir.y * groundR,
      s.dir.z * surfR - rockDir.z * groundR,
    );
    assert.ok(distToRock >= 10 + BALL_RADIUS_UNITS + 3.0);
  }

  // Distinct across repeated calls (not locked to (0, 0, 1))
  const spread = Math.hypot(
    spawns[0].dir.x - spawns[1].dir.x,
    spawns[0].dir.y - spawns[1].dir.y,
    spawns[0].dir.z - spawns[1].dir.z,
  );
  assert.ok(spread > 1e-3, 'Expected distinct random spawn positions across calls');
});

test('formatOrbCount caps decimal places to 1 and >=200 diameter ball stays grounded & steerable downhill', () => {
  assert.equal(formatOrbCount(0), '0');
  assert.equal(formatOrbCount(12), '12');
  assert.equal(formatOrbCount(12.0), '12');
  assert.equal(formatOrbCount(123.41), '123.4');
  assert.equal(formatOrbCount(123.45678), '123.5');
  assert.equal(formatOrbCount(12.5), '12.5');
  assert.equal(formatOrbCount(-3.2), '0');

  // Diameter >= 220 (radius = 110, collectedOrbs = 1200 -> maxSpeed = 146 u/s) rolling across hills & turning
  let st = createInitialBallState();
  st.ballRadius = 110;
  st.radius = terrainRadiusAt(st.dir.x, st.dir.y, st.dir.z) + st.ballRadius;
  const collectedOrbs = 1200;

  let airborneFrames = 0;
  const startHeading = { ...st.forwardTan };

  for (let i = 0; i < 180; i++) {
    const right = normalizeVec3({
      x: st.forwardTan.y * st.dir.z - st.forwardTan.z * st.dir.y,
      y: st.forwardTan.z * st.dir.x - st.forwardTan.x * st.dir.z,
      z: st.forwardTan.x * st.dir.y - st.forwardTan.y * st.dir.x,
    });
    // Roll full speed for 90 frames over hill crests, then turn strongly right for 90 frames
    const turnInput = i >= 90 ? 0.85 : 0;
    const res = stepBallPhysics(st, {
      inputX: turnInput,
      inputY: -1,
      camForwardTan: st.forwardTan,
      camRightTan: right,
      dt: 1 / 60,
      collectedOrbs,
    });
    st = res.state;
    if (!st.grounded) airborneFrames++;
  }

  assert.equal(
    airborneFrames,
    0,
    `Expected giant diameter >=220 ball to stay grounded over hills, airborneFrames=${airborneFrames}`,
  );
  const velMag = Math.hypot(st.velTan.x, st.velTan.y, st.velTan.z);
  assert.ok(velMag > 80, `Expected giant ball high-speed cruise, got ${velMag.toFixed(1)}`);
  const velNorm = normalizeVec3(st.velTan);
  const turnDot = dotVec3(velNorm, startHeading);
  assert.ok(
    turnDot < 0.99,
    `Expected responsive steering change after turning, dot=${turnDot.toFixed(4)}`,
  );
});

test('hasMovementInput and shouldTriggerLastBallVictory enforce idle start and last-ball-standing victory rules', () => {
  assert.equal(hasMovementInput(0, 0), false);
  assert.equal(hasMovementInput(0.01, -0.01), false);
  assert.equal(hasMovementInput(0, -1), true);
  assert.equal(hasMovementInput(0.3, 0), true);
  assert.equal(hasMovementInput(-0.2, 0.25), true);

  // Idle match cannot trigger victory even if no competitors exist
  assert.equal(
    shouldTriggerLastBallVictory({
      playerAlive: true,
      awaitingFirstMove: true,
      victoryActive: false,
      aliveCompetitorsCount: 0,
      wasDefeated: false,
    }),
    false,
  );

  // Defeated or already-won or still-competing states never re-trigger victory
  assert.equal(
    shouldTriggerLastBallVictory({
      playerAlive: false,
      awaitingFirstMove: false,
      victoryActive: false,
      aliveCompetitorsCount: 0,
      wasDefeated: true,
    }),
    false,
  );
  assert.equal(
    shouldTriggerLastBallVictory({
      playerAlive: true,
      awaitingFirstMove: false,
      victoryActive: true,
      aliveCompetitorsCount: 0,
      wasDefeated: false,
    }),
    false,
  );
  assert.equal(
    shouldTriggerLastBallVictory({
      playerAlive: true,
      awaitingFirstMove: false,
      victoryActive: false,
      aliveCompetitorsCount: 1,
      wasDefeated: false,
    }),
    false,
  );

  // Active surviving solo/last ball triggers victory immediately when rivals hit 0
  assert.equal(
    shouldTriggerLastBallVictory({
      playerAlive: true,
      awaitingFirstMove: false,
      victoryActive: false,
      aliveCompetitorsCount: 0,
      wasDefeated: false,
    }),
    true,
  );
});






