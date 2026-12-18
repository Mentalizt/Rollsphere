import * as THREE from 'three';
import { mergeVertices } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { AIBallManager } from './aiBalls';
import { AudioEngine } from './AudioEngine';
import {
  AudioSettings,
  computeSphericalAudioAttenuation,
} from './audioSettings';
import {
  BALL_RADIUS_UNITS,
  BASE_CAM_DISTANCE,
  ENERGY_ORB_COUNT,
  GENERAL_UPDATE_INTERVAL_SEC,
  GROWTH_TIER_DIAMETER_STEP,
  METEOR_FALL_DURATION_SEC,
  METEOR_INTERVAL_SEC,
  METEOR_START_TIME_SEC,
  PLANET_BASE_RADIUS,
  SERVER_TICK_INTERVAL_SEC,
  SUN_ORBIT_PERIOD_SEC,
} from './constants';
import { isInsideMeteorBlast, MeteorSystem } from './meteorSystem';
import {
  DisplaySettings,
  loadDisplaySettings,
  saveDisplaySettings,
} from './performanceSettings';
import {
  BiomePropsBundle,
  createBiomeProps,
  createRollingBallGroup,
  EnergyOrbManager,
} from './proceduralAssets';
import {
  createContactShadowTexture,
  createEarthBallBumpTexture,
  createEarthBallTexture,
} from './proceduralTextures';
import { RainSystem } from './rainSystem';
import { OUTER_BLACK_SKY_RADIUS, ProceduralSkyDome } from './skyDome';
import {
  computeEffectiveShadowState,
  computeShadowCameraParams,
  loadShadowSettings,
  sanitizeShadowSettings,
  saveShadowSettings,
  ShadowMapFilterType,
  ShadowSettings,
} from './shadowSettings';
import {
  buildBiomeTerrainMaterial,
  TerrainMaterialBundle,
} from './terrainMaterialFactory';
import {
  advanceFixedFpsGate,
  applyOrbGrowth,
  BallSimState,
  canAbsorbBall,
  CompetingBall,
  computeMeteorSkyStartPos,
  computePlayerSizeRank,
  createInitialBallState,
  createRandomInitialBallState,
  dotVec3,
  getBiomeWeights,
  halveBallDiameter,
  hasMovementInput,
  normalizeVec3,
  ObstacleCollider,
  parallelTransport,
  pickSafeMeteorTargetDir,
  resolveBallPairInteraction,
  shouldTriggerLastBallVictory,
  snapShadowTargetToTexelGrid,
  SpatialColliderGrid,
  stepBallPhysics,
  terrainHeightAt,
  terrainNormalAt,
  terrainRadiusAt,
  Vec3,
} from './terrainMath';
import type {
  CompactAISnapshot,
  NetworkPlayerState,
} from './multiplayerTypes';
import { TrailSystem } from './trailSystem';

const VICTORY_CINEMATIC_DURATION_SEC = 4.2;

export interface SoloVictoryInfo {
  diameter: number;
  orbs: number;
  elapsedTime: number;
  durationSec: number;
}

export interface MultiplayerWorldCallbacks {
  onSendPlayerState?: (state: {
    epoch: number;
    dir: Vec3;
    radius: number;
    velTan: Vec3;
    forwardTan: Vec3;
  }) => void;
  onCollectOrbs?: (indices: number[], dir: Vec3, radius: number) => void;
  onSmashObstacles?: (ids: number[], impactDir: Vec3) => void;
  onSoloPlayerDied?: () => void;
  onSoloVictory?: (info: SoloVictoryInfo) => void;
  onSoloVictoryReset?: () => void;
}

export interface WorldSnapshot {
  ballRadius: number;
  ballDiameter: number;
  collectedOrbs: number;
  activeOrbCount: number;
  collisionCount: number;
  smashedTreesCount: number;
  aiAliveCount: number;
  totalBallsCount: number;
  biggestRank: number;
  aiMaxRadius: number;
  sunAngleDeg: number;
  rainIntensity: number;
  localRainIntensity: number;
  rainCeilingHeight: number;
  shadowTier: number;
  stormCenterDir: { x: number; y: number; z: number };
  ballPos: { x: number; y: number; z: number };
  speed: number;
  elapsedTime: number;
  skyDomeScale: number;
  activeMeteorsCount: number;
  awaitingStart: boolean;
  victoryActive: boolean;
}

export class WorldEngine {
  private readonly container: HTMLElement;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly isSoftwareGl: boolean;
  private readonly maxAniso: number;
  private skyDomeScale = 1.0;

  private readonly planetGeo: THREE.BufferGeometry;
  private readonly terrainMatBundle: TerrainMaterialBundle;
  private readonly planetMesh: THREE.Mesh;

  private readonly skyDome: ProceduralSkyDome;

  private readonly ballAsset: { group: THREE.Group; dispose: () => void };
  private readonly propsAsset: BiomePropsBundle;
  private readonly colliderGrid: SpatialColliderGrid;
  private readonly nearbyColliders: ObstacleCollider[] = [];
  private readonly orbManager: EnergyOrbManager;
  private readonly aiBalls: AIBallManager;

  private readonly contactShadowTex: THREE.CanvasTexture;
  private readonly contactShadowGeo: THREE.CircleGeometry;
  private readonly contactShadowMat: THREE.MeshBasicMaterial;
  private readonly contactShadowMesh: THREE.Mesh;

  private readonly ambientLight: THREE.AmbientLight;
  private readonly sunLight: THREE.DirectionalLight;
  private readonly hemiLight: THREE.HemisphereLight;
  private readonly rimLight: THREE.DirectionalLight;
  private readonly trailSystem: TrailSystem;
  private readonly rainSystem: RainSystem;
  private readonly meteorSystem: MeteorSystem;
  private nextMeteorAt = METEOR_START_TIME_SEC;
  private meteorSeq = 1;
  private shadowFrustumHalf = 92;
  private currentShadowTier = -1;
  private displaySettings: DisplaySettings = loadDisplaySettings();
  private shadowSettings: ShadowSettings = sanitizeShadowSettings({
    ...loadShadowSettings(),
    enabled: this.displaySettings.shadowsEnabled,
  });
  private currentShadowMaskKey = '';
  private currentShadowMapType: ShadowMapFilterType = this.shadowSettings.mapType;
  private currentShadowMapSize = this.shadowSettings.mapSize;
  private growthBoostTimer: number | null = null;
  private lastGrowthTier = 0;
  private readonly audio = new AudioEngine();
  private readonly _otherAliveRadiiScratch: number[] = [];

  // Multiplayer state & remote player visuals
  private multiplayerActive = false;
  private matchSeq = 0;
  private selfPlayerId: string | null = null;
  private playerEpoch = 0;
  private mpCallbacks: MultiplayerWorldCallbacks = {};
  private lastNetSendMs = 0;
  private lastLocalOrbCollectMs = 0;
  private readonly remotePlayersGroup = new THREE.Group();
  private readonly remoteEarthTex: THREE.CanvasTexture;
  private readonly remoteEarthBump: THREE.CanvasTexture;
  private readonly remoteSphereGeo: THREE.SphereGeometry;
  private readonly remotePlayers = new Map<
    string,
    {
      id: string;
      code: string;
      group: THREE.Group;
      mesh: THREE.Mesh;
      mat: THREE.MeshStandardMaterial;
      shadowMesh: THREE.Mesh;
      labelSprite: THREE.Sprite;
      labelTex: THREE.CanvasTexture;
      labelMat: THREE.SpriteMaterial;
      dir: Vec3;
      targetDir: Vec3;
      radius: number;
      ballRadius: number;
      targetBallRadius: number;
      alive: boolean;
      collectedOrbs: number;
      velTan: Vec3;
      rotQuat: THREE.Quaternion;
    }
  >();
  private readonly _collectedOrbIndicesScratch: number[] = [];

  // Simulation state
  private simState: BallSimState = createInitialBallState();
  private visualBallRadius = BALL_RADIUS_UNITS;
  private collectedOrbs = 0;
  private collisionCount = 0;
  private smashedTreesCount = 0;
  private ballRotQuat = new THREE.Quaternion();

  // 5-minute sun orbit basis vectors (orthonormal) — side-right start so cast shadows sweep visibly across the meadow
  private readonly sunOrbitU = new THREE.Vector3(0.76, -0.24, 0.60).normalize();
  private readonly sunOrbitV = new THREE.Vector3(-0.56, 0.42, 0.71);
  private readonly sunDir = new THREE.Vector3();

  // Auto-follow chase camera
  private camForwardLocal = new THREE.Vector3();
  private readonly camPitch = 0.36;

  private camPosSmooth = new THREE.Vector3();
  private camLookSmooth = new THREE.Vector3();
  private camUpSmooth = new THREE.Vector3();
  private camDistSmooth = BASE_CAM_DISTANCE;

  // Input state
  private joystickX = 0;
  private joystickY = 0;
  private keysPressed = new Set<string>();

  // Loop & lifecycle
  private frameId = 0;
  private lastTimeMs = 0;
  private nextFrameDueMs = 0;
  private elapsedSimTime = 0;
  private visualTimeSec = 0;
  private awaitingFirstMove = true;
  private victoryActive = false;
  private victoryElapsed = 0;
  private victoryBurstAccum = 0;
  private victoryResetFired = false;
  private baseCameraFov = 56;
  private generalTickAccum = GENERAL_UPDATE_INTERVAL_SEC;
  private camDistFromCenter = BASE_CAM_DISTANCE + PLANET_BASE_RADIUS;
  private readonly _camUnitDir: Vec3 = { x: 0, y: 0, z: 1 };
  private paused = false;
  private disposed = false;
  private readonly resizeObserver: ResizeObserver;
  private lastRenderWidth = 0;
  private lastRenderHeight = 0;
  private lastRenderScale = 0;
  private pendingResize = false;
  private pausedResizeRaf = 0;
  private readonly fullscreenResizeTimers: number[] = [];
  private readonly _sunBaseColor = new THREE.Color(0xfff1d6);
  private readonly _victorySunColor = new THREE.Color(0xffe194);
  private readonly _cinFwd = new THREE.Vector3();
  private readonly _cinRight = new THREE.Vector3();

  // Pre-allocated scratch math objects (zero GC in tick)
  private readonly _up = new THREE.Vector3();
  private readonly _fwd = new THREE.Vector3();
  private readonly _right = new THREE.Vector3();
  private readonly _velDir = new THREE.Vector3();
  private readonly _turnQuat = new THREE.Quaternion();
  private readonly _ballPos = new THREE.Vector3();
  private readonly _desiredCamPos = new THREE.Vector3();
  private readonly _desiredLook = new THREE.Vector3();
  private readonly _rollAxis = new THREE.Vector3();
  private readonly _dispVec = new THREE.Vector3();
  private readonly _surfNormal = new THREE.Vector3();
  private readonly _deltaQuat = new THREE.Quaternion();
  private readonly _tmpVec = new THREE.Vector3();
  private readonly _camOffsetCurr = new THREE.Vector3();
  private readonly _camOffsetDes = new THREE.Vector3();
  private readonly _smashedIdsScratch: number[] = [];

  constructor(
    container: HTMLElement,
    callbacks: MultiplayerWorldCallbacks = {},
  ) {
    this.container = container;
    this.mpCallbacks = callbacks;

    // Complete orthonormal basis for the 5-minute sun orbit
    this.sunOrbitV
      .addScaledVector(this.sunOrbitU, -this.sunOrbitV.dot(this.sunOrbitU))
      .normalize();

    this.isSoftwareGl = (() => {
      const probe = document.createElement('canvas');
      const gl = probe.getContext('webgl2');
      if (!gl) return true;
      const ext = gl.getExtension('WEBGL_debug_renderer_info');
      const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
      const gpu = String(gl.getParameter(param));
      gl.getExtension('WEBGL_lose_context')?.loseContext();
      return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
    })();

    const renderCanvas = document.createElement('canvas');
    const customGl = renderCanvas.getContext('webgl2', {
      alpha: false,
      antialias: false,
      depth: true,
      stencil: false,
      powerPreference: 'high-performance',
      desynchronized: false,
    });

    this.renderer = new THREE.WebGLRenderer({
      canvas: renderCanvas,
      context: customGl ?? undefined,
      antialias: false,
      powerPreference: 'high-performance',
    });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.12;

    // 512x512 PCFShadowMap tuned for crisp spherical terrain & obstacle shadows
    this.renderer.shadowMap.enabled = this.shadowSettings.enabled;
    this.renderer.shadowMap.autoUpdate = this.shadowSettings.autoUpdate;
    this.renderer.shadowMap.type = this.toThreeShadowType(this.shadowSettings.mapType);
    this.maxAniso = 1;

    const width = container.clientWidth || window.innerWidth;
    const height = container.clientHeight || window.innerHeight;
    this.renderer.domElement.style.display = 'block';
    this.renderer.domElement.style.width = '100%';
    this.renderer.domElement.style.height = '100%';
    this.renderer.domElement.setAttribute('data-testid', 'terrain-canvas');
    container.appendChild(this.renderer.domElement);

    this.renderer.domElement.addEventListener('webglcontextlost', (e) => {
      e.preventDefault();
    });

    const fogColor = new THREE.Color(0x06161a);
    const fogDensity = 0.00046;

    this.scene = new THREE.Scene();
    this.scene.background = fogColor.clone();
    this.scene.fog = new THREE.FogExp2(0x06161a, fogDensity);

    this.camera = new THREE.PerspectiveCamera(56, width / height, 0.25, 4200);
    this.applyRendererSize();

    // Sky dome with dark twilight atmosphere + orbiting sun + outer plain black sky dome
    this.skyDome = new ProceduralSkyDome();
    this.scene.add(this.skyDome.group);

    this.ambientLight = new THREE.AmbientLight(0xaadede, 0.44);
    this.scene.add(this.ambientLight);

    this.hemiLight = new THREE.HemisphereLight(0x9eeae4, 0x355044, 0.48);
    this.scene.add(this.hemiLight);

    this.sunLight = new THREE.DirectionalLight(0xfff1d6, 3.4);
    this.sunLight.castShadow = this.shadowSettings.enabled;
    this.sunLight.shadow.mapSize.set(this.shadowSettings.mapSize, this.shadowSettings.mapSize);
    this.sunLight.shadow.radius = this.shadowSettings.radius;
    this.sunLight.shadow.blurSamples = this.shadowSettings.blurSamples;
    this.sunLight.shadow.intensity = this.shadowSettings.intensity;
    const initCam = computeShadowCameraParams(BALL_RADIUS_UNITS, this.shadowSettings);
    this.shadowFrustumHalf = initCam.frustumHalf;
    this.sunLight.shadow.camera.left = -initCam.frustumHalf;
    this.sunLight.shadow.camera.right = initCam.frustumHalf;
    this.sunLight.shadow.camera.top = initCam.frustumHalf;
    this.sunLight.shadow.camera.bottom = -initCam.frustumHalf;
    this.sunLight.shadow.camera.near = initCam.near;
    this.sunLight.shadow.camera.far = initCam.far;
    this.sunLight.shadow.camera.updateProjectionMatrix();
    this.sunLight.shadow.bias = this.shadowSettings.bias;
    this.sunLight.shadow.normalBias = this.shadowSettings.normalBias;
    this.scene.add(this.sunLight);
    this.scene.add(this.sunLight.target);

    this.rimLight = new THREE.DirectionalLight(0x7ef2e2, 0.18);
    this.rimLight.position.set(-480, -320, -450);
    this.scene.add(this.rimLight);

    // Build 2000x2000 spherical planet geometry with Grass, Snow, Desert biome attributes
    const rawIco = new THREE.IcosahedronGeometry(1, 60);
    rawIco.deleteAttribute('normal');
    rawIco.deleteAttribute('uv');
    this.planetGeo = mergeVertices(rawIco, 1e-4);
    rawIco.dispose();

    const posAttr = this.planetGeo.attributes.position as THREE.BufferAttribute;
    const vertCount = posAttr.count;
    const biomeAttr = new Float32Array(vertCount * 3);

    for (let i = 0; i < vertCount; i++) {
      const vx = posAttr.getX(i);
      const vy = posAttr.getY(i);
      const vz = posAttr.getZ(i);
      const inv = 1 / (Math.hypot(vx, vy, vz) || 1);
      const nx = vx * inv;
      const ny = vy * inv;
      const nz = vz * inv;

      const elev = terrainHeightAt(nx, ny, nz);
      const r = PLANET_BASE_RADIUS + elev;
      posAttr.setXYZ(i, nx * r, ny * r, nz * r);

      const bw = getBiomeWeights(nx, ny, nz, elev);
      biomeAttr[i * 3 + 0] = bw.grass;
      biomeAttr[i * 3 + 1] = bw.snow;
      biomeAttr[i * 3 + 2] = bw.desert;
    }

    this.planetGeo.setAttribute('aBiome', new THREE.BufferAttribute(biomeAttr, 3));
    this.planetGeo.computeVertexNormals();
    this.planetGeo.computeBoundingSphere();

    this.terrainMatBundle = buildBiomeTerrainMaterial(this.maxAniso);
    this.planetMesh = new THREE.Mesh(this.planetGeo, this.terrainMatBundle.material);
    this.planetMesh.receiveShadow = this.shadowSettings.enabled;
    this.planetMesh.updateMatrix();
    this.planetMesh.matrixAutoUpdate = false;
    this.scene.add(this.planetMesh);

    // Pure smooth earth/soil explorer sphere (starts at 2 birim tall, 1:1 visual/collision size)
    this.ballAsset = createRollingBallGroup(this.maxAniso, this.shadowSettings.enabled);
    this.scene.add(this.ballAsset.group);

    // Contact shadow beneath the player ball
    this.contactShadowTex = createContactShadowTexture();
    this.contactShadowGeo = new THREE.CircleGeometry(BALL_RADIUS_UNITS * 1.18, 24);
    this.contactShadowMat = new THREE.MeshBasicMaterial({
      map: this.contactShadowTex,
      transparent: true,
      depthWrite: false,
      opacity: 0.56,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    });
    this.contactShadowMesh = new THREE.Mesh(this.contactShadowGeo, this.contactShadowMat);
    this.contactShadowMesh.visible = this.shadowSettings.enabled;
    this.contactShadowMesh.renderOrder = 1;
    this.scene.add(this.contactShadowMesh);

    // High-quality 5-50 birim trees & rocks with trunk / farthest-corner colliders
    this.propsAsset = createBiomeProps(this.maxAniso, this.shadowSettings.enabled);
    this.propsAsset.setStaticMatricesEnabled(true);
    this.scene.add(this.propsAsset.group);
    this.colliderGrid = new SpatialColliderGrid(this.propsAsset.colliders);

    // 500 collectible 1x1x1 energy orbs with 56-unit vertical light beams
    this.orbManager = new EnergyOrbManager(this.colliderGrid);
    this.scene.add(this.orbManager.group);

    // 50 autonomous soil AI competitor balls
    this.aiBalls = new AIBallManager(
      this.maxAniso,
      this.shadowSettings.enabled,
      this.colliderGrid,
    );
    this.scene.add(this.aiBalls.group);

    // Realistic organic ground track + biome dust particles
    this.trailSystem = new TrailSystem(fogColor, fogDensity);
    this.scene.add(this.trailSystem.group);

    // Periodic high-altitude heavy rainstorm system
    this.rainSystem = new RainSystem();
    this.scene.add(this.rainSystem.group);

    // 5-minute sky meteor strikes
    this.meteorSystem = new MeteorSystem();
    this.scene.add(this.meteorSystem.group);

    // Remote multiplayer players container & shared geometry/textures
    this.remoteEarthTex = createEarthBallTexture(this.maxAniso);
    this.remoteEarthBump = createEarthBallBumpTexture(this.maxAniso);
    this.remoteSphereGeo = new THREE.SphereGeometry(BALL_RADIUS_UNITS, 32, 24);
    this.scene.add(this.remotePlayersGroup);

    this.resetWorld();

    if (!this.isSoftwareGl) {
      this.renderer.compile(this.scene, this.camera);
    }
    this.renderer.render(this.scene, this.camera);

    const dbgWin = window as unknown as {
      __WORLD_SNAPSHOT__?: () => WorldSnapshot;
      __WORLD_SET_RAIN__?: (intensity: number | null) => void;
      __WORLD_SET_RADIUS__?: (r: number) => void;
      __WORLD_SET_TIME__?: (t: number) => void;
      __WORLD_TRIGGER_METEOR__?: (aheadOfPlayer?: boolean) => void;
      __WORLD_SPAWN_PREDATOR__?: () => void;
      __WORLD_TELEPORT_DIR__?: (dir: Vec3) => void;
      __WORLD_TRIGGER_EASTER_EGG__?: () => void;
      __WORLD_FORCE_VICTORY__?: () => void;
      __WORLD_DEBUG__?: () => Record<string, unknown>;
    };
    dbgWin.__WORLD_SNAPSHOT__ = () => this.getSnapshot();
    dbgWin.__WORLD_SET_RAIN__ = (intensity: number | null) => {
      this.rainSystem.setDebugOverride(intensity);
      const maxBallRadius = Math.max(this.visualBallRadius, this.aiBalls.getMaxRadius());
      const rainRes = this.rainSystem.update(
        this.elapsedSimTime,
        0.016,
        this.simState.dir,
        this.camera.position,
        maxBallRadius,
        this.sunDir,
      );
      this.skyDome.setRainIntensity(rainRes.localIntensity);
      this.renderer.render(this.scene, this.camera);
    };
    dbgWin.__WORLD_SET_RADIUS__ = (r: number) => {
      const gR = terrainRadiusAt(this.simState.dir.x, this.simState.dir.y, this.simState.dir.z);
      this.simState = {
        ...this.simState,
        ballRadius: r,
        radius: gR + r,
      };
      this.visualBallRadius = r;
      this.syncBallAndCamera(1.0, true);
      this.runGeneralPeriodicUpdates(true);
      const maxBallRadius = Math.max(this.visualBallRadius, this.aiBalls.getMaxRadius());
      this.rainSystem.update(
        this.elapsedSimTime,
        0.016,
        this.simState.dir,
        this.camera.position,
        maxBallRadius,
        this.sunDir,
      );
      this.orbManager.stepVisuals(
        this.elapsedSimTime,
        0.016,
        this._camUnitDir,
        this.camDistFromCenter,
      );
      this.aiBalls.syncMeshes(this._camUnitDir, this.camDistFromCenter);
      this.renderer.render(this.scene, this.camera);
    };
    dbgWin.__WORLD_SET_TIME__ = (t: number) => {
      this.elapsedSimTime = Math.max(0, t);
      this.nextMeteorAt =
        this.elapsedSimTime < METEOR_START_TIME_SEC ? METEOR_START_TIME_SEC : this.elapsedSimTime;
      this.updateSunOrbit();
    };
    dbgWin.__WORLD_TRIGGER_METEOR__ = (aheadOfPlayer = false) => {
      const maxR = Math.max(BALL_RADIUS_UNITS, this.simState.ballRadius, this.aiBalls.getMaxRadius());
      let targetDir: Vec3;
      if (aheadOfPlayer) {
        this.computeChaseBasis();
        const distUnits = maxR + this.simState.ballRadius + 88;
        targetDir = normalizeVec3({
          x: this.simState.dir.x * PLANET_BASE_RADIUS + this._fwd.x * distUnits,
          y: this.simState.dir.y * PLANET_BASE_RADIUS + this._fwd.y * distUnits,
          z: this.simState.dir.z * PLANET_BASE_RADIUS + this._fwd.z * distUnits,
        });
      } else {
        targetDir = pickSafeMeteorTargetDir(
          [{ dir: this.simState.dir, ballRadius: this.simState.ballRadius }],
          maxR,
        );
      }
      const startPos = computeMeteorSkyStartPos(targetDir, maxR);
      this.meteorSystem.spawnMeteor(
        this.meteorSeq++,
        targetDir,
        maxR,
        METEOR_FALL_DURATION_SEC,
        startPos,
        false,
      );
    };
    dbgWin.__WORLD_SPAWN_PREDATOR__ = () => {
      const agents = this.aiBalls.getAgentsReadonly();
      if (agents.length === 0) return;
      const ai0 = agents[0];
      const predatorR = Math.max(4.0, this.simState.ballRadius * 2.6);
      const offsetDir = normalizeVec3({
        x: this.simState.dir.x + this.simState.forwardTan.x * 0.001,
        y: this.simState.dir.y + this.simState.forwardTan.y * 0.001,
        z: this.simState.dir.z + this.simState.forwardTan.z * 0.001,
      });
      ai0.alive = true;
      ai0.dir = offsetDir;
      ai0.ballRadius = predatorR;
      ai0.radius = terrainRadiusAt(offsetDir.x, offsetDir.y, offsetDir.z) + predatorR;
      ai0.velTan = { x: 0, y: 0, z: 0 };
      this.aiBalls.syncMeshes(this._camUnitDir, this.camDistFromCenter);
      this.renderer.render(this.scene, this.camera);
    };
    dbgWin.__WORLD_TELEPORT_DIR__ = (dir: Vec3) => {
      if (!dir || !Number.isFinite(dir.x) || !Number.isFinite(dir.y) || !Number.isFinite(dir.z)) {
        return;
      }
      const nd = normalizeVec3(dir);
      const gR = terrainRadiusAt(nd.x, nd.y, nd.z);
      const ref: Vec3 = Math.abs(nd.y) < 0.9 ? { x: 0, y: 1, z: 0 } : { x: 1, y: 0, z: 0 };
      const fwd = normalizeVec3({
        x: ref.y * nd.z - ref.z * nd.y,
        y: ref.z * nd.x - ref.x * nd.z,
        z: ref.x * nd.y - ref.y * nd.x,
      });
      this.simState = {
        ...this.simState,
        dir: nd,
        radius: gR + this.simState.ballRadius,
        velTan: { x: 0, y: 0, z: 0 },
        forwardTan: fwd,
      };
      this.camForwardLocal.set(fwd.x, fwd.y, fwd.z);
      this.syncBallAndCamera(1.0, true);
      this.runGeneralPeriodicUpdates(true);
      this.orbManager.stepVisuals(this.elapsedSimTime, 0.016, this._camUnitDir, this.camDistFromCenter);
      this.aiBalls.syncMeshes(this._camUnitDir, this.camDistFromCenter);
      this.renderer.render(this.scene, this.camera);
    };
    dbgWin.__WORLD_TRIGGER_EASTER_EGG__ = () => this.triggerGrowthBoostEasterEgg();
    dbgWin.__WORLD_FORCE_VICTORY__ = () => {
      if (this.multiplayerActive) return;
      this.awaitingFirstMove = false;
      const agents = this.aiBalls.getAgentsReadonly();
      for (let i = 0; i < agents.length; i++) {
        agents[i].alive = false;
      }
      this.aiBalls.syncMeshes(this._camUnitDir, this.camDistFromCenter);
      this.enterVictoryState();
    };
    dbgWin.__WORLD_DEBUG__ = () => {
      const nonHeroDims: Record<string, number[]> = {};
      const heroDims: number[][] = [];
      this.scene.traverse((obj) => {
        if (obj instanceof THREE.Mesh) {
          const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
          const isHero = obj.parent === this.ballAsset.group;
          for (const mat of mats) {
            if (!mat) continue;
            for (const key of ['map', 'bumpMap'] as const) {
              const t = (mat as unknown as Record<string, unknown>)[key];
              if (t instanceof THREE.Texture && t.image) {
                const img = t.image as { width?: number; height?: number };
                const w = img.width ?? 0;
                const h = img.height ?? 0;
                if (isHero) {
                  heroDims.push([w, h]);
                } else {
                  nonHeroDims[`${obj.name || mat.type}:${key}`] = [w, h, t.anisotropy];
                }
              }
            }
          }
        }
      });
      return {
        antialias: Boolean(this.renderer.getContextAttributes()?.antialias),
        pixelRatio: this.renderer.getPixelRatio(),
        resolutionScale: this.displaySettings.resolutionScale,
        anisotropy: this.maxAniso,
        targetFps: this.displaySettings.targetFps,
        shadowsEnabled: this.shadowSettings.enabled,
        visibleProps: this.propsAsset.getVisibleCount(),
        totalProps: this.propsAsset.colliders.length,
        aiAliveCount: this.aiBalls.getAliveCount(),
        aiRenderedCount: this.aiBalls.getRenderedCount(),
        generalCadenceSec: GENERAL_UPDATE_INTERVAL_SEC,
        safePerfEnabled: true,
        skyTransparent: this.skyDome.mesh.material instanceof THREE.Material ? this.skyDome.mesh.material.transparent : null,
        skyRenderOrder: this.skyDome.mesh.renderOrder,
        outerBlackVisible: this.skyDome.outerBlackMesh.visible,
        planetMatrixAutoUpdate: this.planetMesh.matrixAutoUpdate,
        heroDims,
        nonHeroDims,
      };
    };

    window.addEventListener('keydown', this.handleKeyDown);
    window.addEventListener('keyup', this.handleKeyUp);
    window.addEventListener('blur', this.handleWindowBlur);
    window.addEventListener('resize', this.handleResize);
    document.addEventListener('fullscreenchange', this.handleFullscreenChange);

    this.resizeObserver = new ResizeObserver(this.handleResize);
    this.resizeObserver.observe(container);

    this.lastTimeMs = performance.now();
    this.scheduleNextFrame();
  }

  public getSnapshot(): WorldSnapshot {
    const dir = this.simState.dir;
    const aiAgents = this.aiBalls.getAgentsReadonly();
    this._otherAliveRadiiScratch.length = 0;
    let aiAlive = 0;
    for (let i = 0; i < aiAgents.length; i++) {
      if (aiAgents[i].alive) {
        aiAlive++;
        this._otherAliveRadiiScratch.push(aiAgents[i].ballRadius);
      }
    }
    let mpAlive = 1;
    if (this.multiplayerActive) {
      for (const rp of this.remotePlayers.values()) {
        if (rp.alive) {
          mpAlive++;
          this._otherAliveRadiiScratch.push(rp.ballRadius);
        }
      }
    }
    const biggestRank = computePlayerSizeRank(this.simState.ballRadius, this._otherAliveRadiiScratch);
    return {
      ballRadius: this.simState.ballRadius,
      ballDiameter: this.simState.ballRadius * 2,
      collectedOrbs: this.collectedOrbs,
      activeOrbCount: ENERGY_ORB_COUNT,
      collisionCount: this.collisionCount,
      smashedTreesCount: this.smashedTreesCount,
      aiAliveCount: aiAlive,
      totalBallsCount: aiAlive + mpAlive,
      biggestRank,
      aiMaxRadius: this.aiBalls.getMaxRadius(),
      sunAngleDeg: ((this.elapsedSimTime / SUN_ORBIT_PERIOD_SEC) * 360) % 360,
      rainIntensity: this.rainSystem.getIntensity(),
      localRainIntensity: this.rainSystem.getLocalIntensity(),
      rainCeilingHeight: this.rainSystem.getCeilingHeight(),
      shadowTier: this.currentShadowTier,
      stormCenterDir: { ...this.rainSystem.stormDir },
      ballPos: {
        x: dir.x * this.simState.radius,
        y: dir.y * this.simState.radius,
        z: dir.z * this.simState.radius,
      },
      speed: Math.hypot(
        this.simState.velTan.x,
        this.simState.velTan.y,
        this.simState.velTan.z,
      ),
      elapsedTime: this.elapsedSimTime,
      skyDomeScale: this.skyDomeScale,
      activeMeteorsCount: this.meteorSystem.getActiveMeteorCount(),
      awaitingStart: this.awaitingFirstMove,
      victoryActive: this.victoryActive,
    };
  }

  public setMultiplayerCallbacks(callbacks: MultiplayerWorldCallbacks): void {
    this.mpCallbacks = callbacks;
  }

  private createPlayerCodeLabel(code: string, colorHex: number): {
    sprite: THREE.Sprite;
    tex: THREE.CanvasTexture;
    mat: THREE.SpriteMaterial;
  } {
    const canvas = document.createElement('canvas');
    canvas.width = 256;
    canvas.height = 64;
    const ctx = canvas.getContext('2d')!;
    ctx.clearRect(0, 0, 256, 64);
    ctx.fillStyle = 'rgba(10, 14, 20, 0.78)';
    ctx.beginPath();
    ctx.roundRect(24, 8, 208, 44, 10);
    ctx.fill();
    ctx.lineWidth = 3;
    ctx.strokeStyle = `#${colorHex.toString(16).padStart(6, '0')}`;
    ctx.stroke();
    ctx.font = 'bold 28px monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = '#ffffff';
    ctx.fillText(code, 128, 31);

    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    const mat = new THREE.SpriteMaterial({
      map: tex,
      transparent: true,
      depthTest: true,
      depthWrite: false,
    });
    const sprite = new THREE.Sprite(mat);
    sprite.scale.set(4.5, 1.125, 1);
    sprite.renderOrder = 2;
    return { sprite, tex, mat };
  }

  private clearRemotePlayers(): void {
    for (const rp of this.remotePlayers.values()) {
      this.remotePlayersGroup.remove(rp.group);
      this.remotePlayersGroup.remove(rp.shadowMesh);
      this.remotePlayersGroup.remove(rp.labelSprite);
      rp.mat.dispose();
      rp.labelMat.dispose();
      rp.labelTex.dispose();
    }
    this.remotePlayers.clear();
  }

  private upsertRemotePlayer(p: NetworkPlayerState, snapImmediate = false): void {
    let rp = this.remotePlayers.get(p.id);
    if (!rp) {
      const group = new THREE.Group();
      const mat = new THREE.MeshStandardMaterial({
        color: new THREE.Color(p.colorHex).lerp(new THREE.Color(0xffffff), 0.35),
        map: this.remoteEarthTex,
        bumpMap: this.remoteEarthBump,
        bumpScale: 0.08,
        roughness: 0.56,
        metalness: 0.06,
        envMapIntensity: 0.10,
      });
      const mesh = new THREE.Mesh(this.remoteSphereGeo, mat);
      const eff = computeEffectiveShadowState(this.visualBallRadius * 2, this.shadowSettings);
      mesh.castShadow = eff.otherBalls;
      mesh.receiveShadow = eff.otherBalls;
      group.add(mesh);

      const shadowMesh = new THREE.Mesh(this.contactShadowGeo, this.contactShadowMat);
      shadowMesh.renderOrder = 1;
      shadowMesh.visible = eff.contactOtherBalls;

      const label = this.createPlayerCodeLabel(p.code, p.colorHex);
      this.remotePlayersGroup.add(group);
      this.remotePlayersGroup.add(shadowMesh);
      this.remotePlayersGroup.add(label.sprite);

      rp = {
        id: p.id,
        code: p.code,
        group,
        mesh,
        mat,
        shadowMesh,
        labelSprite: label.sprite,
        labelTex: label.tex,
        labelMat: label.mat,
        dir: { ...p.dir },
        targetDir: { ...p.dir },
        radius: p.radius,
        ballRadius: p.ballRadius,
        targetBallRadius: p.ballRadius,
        alive: p.alive,
        collectedOrbs: p.collectedOrbs,
        velTan: { ...p.velTan },
        rotQuat: new THREE.Quaternion(),
      };
      this.remotePlayers.set(p.id, rp);
      snapImmediate = true;
    }

    rp.targetDir = { ...p.dir };
    rp.targetBallRadius = p.ballRadius;
    rp.alive = p.alive;
    rp.collectedOrbs = p.collectedOrbs;
    rp.velTan = { ...p.velTan };
    if (snapImmediate) {
      rp.dir = { ...p.dir };
      rp.ballRadius = p.ballRadius;
      rp.radius = p.radius;
    }
  }

  public startMultiplayerMatch(payload: {
    selfPlayerId: string;
    matchSeq?: number;
    elapsedTime: number;
    players: NetworkPlayerState[];
    orbs: Vec3[];
    ai: CompactAISnapshot[];
    destroyedObstacleIds: number[];
  }): void {
    this.setPaused(true);
    this.multiplayerActive = true;
    this.awaitingFirstMove = true;
    this.visualTimeSec = 0;
    this.victoryActive = false;
    this.victoryElapsed = 0;
    this.victoryBurstAccum = 0;
    this.victoryResetFired = false;
    this.matchSeq = payload.matchSeq ?? this.matchSeq + 1;
    this.selfPlayerId = payload.selfPlayerId;
    this.elapsedSimTime = payload.elapsedTime;
    this.generalTickAccum = GENERAL_UPDATE_INTERVAL_SEC;
    this.lastLocalOrbCollectMs = 0;
    this.nextMeteorAt =
      payload.elapsedTime < METEOR_START_TIME_SEC ? METEOR_START_TIME_SEC : payload.elapsedTime + METEOR_INTERVAL_SEC;
    this.collisionCount = 0;
    this.smashedTreesCount = 0;
    this.lastGrowthTier = 0;
    this.sunLight.color.copy(this._sunBaseColor);
    this.camera.fov = this.baseCameraFov;
    this.camera.updateProjectionMatrix();
    this.meteorSystem.reset();

    this.propsAsset.restoreAllObstacles();
    if (payload.destroyedObstacleIds.length > 0) {
      this.applyRemoteObstaclesSmashed(payload.destroyedObstacleIds, { x: 0, y: 1, z: 0 });
    }

    this.orbManager.setAllOrbs(payload.orbs);
    this.aiBalls.applyServerSnapshots(payload.ai, 1.0);
    this.aiBalls.syncMeshes();

    this.clearRemotePlayers();
    for (let i = 0; i < payload.players.length; i++) {
      const p = payload.players[i];
      if (p.id === payload.selfPlayerId) {
        this.playerEpoch = p.epoch ?? 0;
        const groundR = terrainRadiusAt(p.dir.x, p.dir.y, p.dir.z);
        this.simState = {
          dir: { ...p.dir },
          radius: groundR + p.ballRadius,
          ballRadius: p.ballRadius,
          radialVel: 0,
          velTan: { x: 0, y: 0, z: 0 },
          grounded: true,
          forwardTan: normalizeVec3(p.forwardTan),
        };
        this.visualBallRadius = p.ballRadius;
        this.collectedOrbs = p.collectedOrbs;
        this.ballRotQuat.identity();
        this.camForwardLocal.set(
          this.simState.forwardTan.x,
          this.simState.forwardTan.y,
          this.simState.forwardTan.z,
        );
        this.trailSystem.reset();
        this.updateSunOrbit();
        this.syncBallAndCamera(1.0, true);
        this.runGeneralPeriodicUpdates(true);
      } else {
        this.upsertRemotePlayer(p, true);
      }
    }
    this.syncRemotePlayers(1.0);
    this.orbManager.stepVisuals(
      this.elapsedSimTime,
      0.016,
      this._camUnitDir,
      this.camDistFromCenter,
    );
    this.aiBalls.syncMeshes(this._camUnitDir, this.camDistFromCenter);
    this.renderer.render(this.scene, this.camera);
  }

  public beginMultiplayerMatch(): void {
    this.lastNetSendMs = 0;
    this.setPaused(false);
  }

  public applyMultiplayerState(payload: {
    matchSeq?: number;
    elapsedTime: number;
    players: NetworkPlayerState[];
    ai: CompactAISnapshot[];
  }): void {
    if (!this.multiplayerActive || this.paused) return;
    if (payload.matchSeq !== undefined && payload.matchSeq !== this.matchSeq) return;
    if (
      this.awaitingFirstMove &&
      (payload.elapsedTime > 0.001 ||
        payload.players.some(
          (pl) => Math.hypot(pl.velTan.x, pl.velTan.y, pl.velTan.z) > 0.05,
        ))
    ) {
      this.awaitingFirstMove = false;
    }
    this.elapsedSimTime = payload.elapsedTime;
    this.aiBalls.applyServerSnapshots(payload.ai, SERVER_TICK_INTERVAL_SEC);

    const now = performance.now();
    const activeIds = new Set<string>();
    for (let i = 0; i < payload.players.length; i++) {
      const p = payload.players[i];
      if (p.id === this.selfPlayerId) {
        if ((p.epoch ?? 0) >= this.playerEpoch) {
          this.playerEpoch = p.epoch ?? this.playerEpoch;
          const serverHigher =
            p.collectedOrbs > this.collectedOrbs || p.ballRadius > this.simState.ballRadius + 1e-4;
          const serverShrank = p.ballRadius < this.simState.ballRadius - 1e-4;
          const driftExpired =
            now - this.lastLocalOrbCollectMs > 900 &&
            (Math.abs(p.collectedOrbs - this.collectedOrbs) > 0 ||
              Math.abs(p.ballRadius - this.simState.ballRadius) > 1e-3);
          if (serverHigher || serverShrank || driftExpired) {
            this.collectedOrbs = p.collectedOrbs;
            const groundR = terrainRadiusAt(
              this.simState.dir.x,
              this.simState.dir.y,
              this.simState.dir.z,
            );
            this.simState = {
              ...this.simState,
              ballRadius: p.ballRadius,
              radius: Math.max(groundR + p.ballRadius, this.simState.radius + (p.ballRadius - this.simState.ballRadius)),
            };
          }
        }
      } else {
        activeIds.add(p.id);
        this.upsertRemotePlayer(p, false);
      }
    }
    for (const id of Array.from(this.remotePlayers.keys())) {
      if (!activeIds.has(id)) {
        const rp = this.remotePlayers.get(id)!;
        this.remotePlayersGroup.remove(rp.group);
        this.remotePlayersGroup.remove(rp.shadowMesh);
        this.remotePlayersGroup.remove(rp.labelSprite);
        rp.mat.dispose();
        rp.labelMat.dispose();
        rp.labelTex.dispose();
        this.remotePlayers.delete(id);
      }
    }
  }

  public applyRemoteOrbCollected(payload: {
    index: number;
    newDir: Vec3;
    collectorPlayerId?: string;
    collectorBallRadius?: number;
    collectorOrbs?: number;
  }): void {
    this.orbManager.setOrbAt(payload.index, payload.newDir);
    if (
      this.multiplayerActive &&
      payload.collectorPlayerId === this.selfPlayerId &&
      payload.collectorBallRadius !== undefined &&
      payload.collectorOrbs !== undefined
    ) {
      this.collectedOrbs = Math.max(this.collectedOrbs, payload.collectorOrbs);
      const groundR = terrainRadiusAt(this.simState.dir.x, this.simState.dir.y, this.simState.dir.z);
      this.simState = {
        ...this.simState,
        ballRadius: Math.max(this.simState.ballRadius, payload.collectorBallRadius),
        radius: Math.max(this.simState.radius, groundR + payload.collectorBallRadius),
      };
    }
  }

  public applyRemoteObstaclesSmashed(ids: number[], impactDir: Vec3): void {
    const colliders = this.propsAsset.colliders;
    for (let i = 0; i < ids.length; i++) {
      const id = ids[i];
      const col = colliders[id - 1];
      if (col && col.id === id && !col.destroyed) {
        col.destroyed = true;
      }
      this.propsAsset.smashObstacleByColliderId(id, impactDir);
    }
  }

  public handleMeteorSpawn(payload: {
    id: number;
    targetDir: Vec3;
    startPos: Vec3;
    meteorRadius: number;
    fallDuration: number;
  }): void {
    this.meteorSystem.spawnMeteor(
      payload.id,
      payload.targetDir,
      payload.meteorRadius,
      payload.fallDuration,
      payload.startPos,
      true,
    );
    const atten = computeSphericalAudioAttenuation(this.simState.dir, payload.targetDir, 460);
    this.audio.playMeteorSpawn(atten);
  }

  public handleMeteorImpact(payload: {
    id: number;
    targetDir: Vec3;
    meteorRadius: number;
    destroyedObstacleIds: number[];
  }): void {
    this.meteorSystem.triggerImpactVisualOnly(
      payload.id,
      payload.targetDir,
      payload.meteorRadius,
    );
    const atten = computeSphericalAudioAttenuation(this.simState.dir, payload.targetDir, 520);
    this.audio.playMeteorImpact(atten, false);
    if (payload.destroyedObstacleIds.length > 0) {
      this.applyRemoteObstaclesSmashed(payload.destroyedObstacleIds, payload.targetDir);
    }
    this.aiBalls.applyMeteorImpact(payload.targetDir, payload.meteorRadius);
  }

  public handlePlayerEaten(payload: {
    victimId: string;
    killerId?: string;
    newEpoch?: number;
    respawnDir: Vec3;
    respawnForwardTan: Vec3;
  }): void {
    if (!this.multiplayerActive) return;
    if (payload.victimId === this.selfPlayerId) {
      this.audio.playPlayerDefeated();
      this.lastGrowthTier = 0;
      if (payload.newEpoch !== undefined) {
        this.playerEpoch = payload.newEpoch;
      }
      const groundR = terrainRadiusAt(
        payload.respawnDir.x,
        payload.respawnDir.y,
        payload.respawnDir.z,
      );
      this.simState = {
        dir: { ...payload.respawnDir },
        radius: groundR + BALL_RADIUS_UNITS,
        ballRadius: BALL_RADIUS_UNITS,
        radialVel: 0,
        velTan: { x: 0, y: 0, z: 0 },
        grounded: true,
        forwardTan: normalizeVec3(payload.respawnForwardTan),
      };
      this.visualBallRadius = BALL_RADIUS_UNITS;
      this.collectedOrbs = 0;
      this.ballRotQuat.identity();
      this.camForwardLocal.set(
        this.simState.forwardTan.x,
        this.simState.forwardTan.y,
        this.simState.forwardTan.z,
      );
      this.trailSystem.reset();
      this.syncBallAndCamera(1.0, true);
      this.runGeneralPeriodicUpdates(true);
      this.renderer.render(this.scene, this.camera);
    } else {
      if (payload.killerId && payload.killerId === this.selfPlayerId) {
        this.audio.playBallAbsorb(this.simState.ballRadius);
      }
      const rp = this.remotePlayers.get(payload.victimId);
      if (rp) {
        rp.dir = { ...payload.respawnDir };
        rp.targetDir = { ...payload.respawnDir };
        rp.ballRadius = BALL_RADIUS_UNITS;
        rp.targetBallRadius = BALL_RADIUS_UNITS;
        rp.collectedOrbs = 0;
        rp.radius = terrainRadiusAt(rp.dir.x, rp.dir.y, rp.dir.z) + BALL_RADIUS_UNITS;
      }
    }
  }

  public exitMultiplayerMode(): void {
    if (!this.multiplayerActive) return;
    this.multiplayerActive = false;
    this.matchSeq = 0;
    this.selfPlayerId = null;
    this.playerEpoch = 0;
    this.clearRemotePlayers();
    this.setPaused(false);
    this.resetWorld();
  }

  private syncRemotePlayers(dt: number): void {
    const alpha = Math.min(1, 1 - Math.exp(-16 * Math.max(0.001, dt)));
    const eff = computeEffectiveShadowState(this.visualBallRadius * 2, this.shadowSettings);
    for (const rp of this.remotePlayers.values()) {
      rp.group.visible = rp.alive;
      rp.labelSprite.visible = rp.alive;
      rp.shadowMesh.visible = rp.alive && eff.contactOtherBalls;
      rp.mesh.castShadow = eff.otherBalls;
      rp.mesh.receiveShadow = eff.otherBalls;
      if (!rp.alive) continue;

      const oldDir = rp.dir;
      if (dotVec3(oldDir, rp.targetDir) < 0.96) {
        // Large teleport / respawn jump: snap immediately rather than cutting through the globe interior
        rp.dir = { ...rp.targetDir };
        rp.ballRadius = rp.targetBallRadius;
      } else {
        const nx = oldDir.x + (rp.targetDir.x - oldDir.x) * alpha;
        const ny = oldDir.y + (rp.targetDir.y - oldDir.y) * alpha;
        const nz = oldDir.z + (rp.targetDir.z - oldDir.z) * alpha;
        const inv = 1 / (Math.hypot(nx, ny, nz) || 1);
        rp.dir = { x: nx * inv, y: ny * inv, z: nz * inv };
        rp.ballRadius += (rp.targetBallRadius - rp.ballRadius) * alpha;
      }
      const groundR = terrainRadiusAt(rp.dir.x, rp.dir.y, rp.dir.z);
      rp.radius = groundR + rp.ballRadius;

      const dispX = (rp.dir.x - oldDir.x) * rp.radius;
      const dispY = (rp.dir.y - oldDir.y) * rp.radius;
      const dispZ = (rp.dir.z - oldDir.z) * rp.radius;
      const dispLen = Math.hypot(dispX, dispY, dispZ);
      if (dispLen > 1e-5) {
        this._rollAxis.set(rp.dir.x, rp.dir.y, rp.dir.z).cross(this._dispVec.set(dispX, dispY, dispZ));
        const axisLen = this._rollAxis.length();
        if (axisLen > 1e-6) {
          this._rollAxis.divideScalar(axisLen);
          this._deltaQuat.setFromAxisAngle(this._rollAxis, dispLen / rp.ballRadius);
          rp.rotQuat.premultiply(this._deltaQuat).normalize();
        }
      }

      rp.group.position.set(rp.dir.x, rp.dir.y, rp.dir.z).multiplyScalar(rp.radius);
      rp.group.quaternion.copy(rp.rotQuat);
      rp.group.scale.setScalar(rp.ballRadius);

      rp.labelSprite.position
        .set(rp.dir.x, rp.dir.y, rp.dir.z)
        .multiplyScalar(rp.radius + rp.ballRadius * 1.45 + 1.2);
      const labelScale = Math.max(1.0, Math.sqrt(rp.ballRadius));
      rp.labelSprite.scale.set(4.5 * labelScale, 1.125 * labelScale, 1);

      if (rp.shadowMesh.visible) {
        const sn = terrainNormalAt(rp.dir.x, rp.dir.y, rp.dir.z);
        this._surfNormal.set(sn.x, sn.y, sn.z);
        rp.shadowMesh.position
          .set(rp.dir.x, rp.dir.y, rp.dir.z)
          .multiplyScalar(groundR)
          .addScaledVector(this._surfNormal, 0.04);
        rp.shadowMesh.quaternion.setFromUnitVectors(this._tmpVec.set(0, 0, 1), this._surfNormal);
        rp.shadowMesh.scale.setScalar(rp.ballRadius);
      }
    }
  }

  private toThreeShadowType(mapType: ShadowMapFilterType): THREE.ShadowMapType {
    if (mapType === 'basic') return THREE.BasicShadowMap;
    if (mapType === 'vsm') return THREE.VSMShadowMap;
    return THREE.PCFShadowMap;
  }

  public getShadowSettings(): ShadowSettings {
    return { ...this.shadowSettings };
  }

  /**
   * Easter egg growth boost: grows ball diameter by +2 (+1 radius) every 0.5s up to 300 diameter.
   */
  public triggerGrowthBoostEasterEgg(): void {
    if (this.growthBoostTimer !== null) {
      clearInterval(this.growthBoostTimer);
      this.growthBoostTimer = null;
    }
    this.growthBoostTimer = window.setInterval(() => {
      if (this.disposed) {
        if (this.growthBoostTimer !== null) {
          clearInterval(this.growthBoostTimer);
          this.growthBoostTimer = null;
        }
        return;
      }
      if (this.paused) return;
      const currentDiam = this.simState.ballRadius * 2;
      if (currentDiam >= 300) {
        if (this.growthBoostTimer !== null) {
          clearInterval(this.growthBoostTimer);
          this.growthBoostTimer = null;
        }
        return;
      }
      const nextDiam = Math.min(300, currentDiam + 2);
      const nextR = nextDiam / 2;
      const gR = terrainRadiusAt(this.simState.dir.x, this.simState.dir.y, this.simState.dir.z);
      this.simState = {
        ...this.simState,
        ballRadius: nextR,
        radius: gR + nextR,
      };
      this.syncBallAndCamera(1.0, true);
      this.runGeneralPeriodicUpdates(true);
      this.renderer.render(this.scene, this.camera);
    }, 500);
    this.audio.playGrowthMilestone();
  }

  public getAudioSettings(): AudioSettings {
    return this.audio.getSettings();
  }

  public updateAudioSettings(partial: Partial<AudioSettings>): AudioSettings {
    return this.audio.updateSettings(partial);
  }

  public playUiClick(): void {
    this.audio.playUiClick();
  }

  public playWorldReset(): void {
    this.audio.playWorldReset();
  }

  public unlockAudio(): void {
    this.audio.unlock();
  }

  public getDisplaySettings(): DisplaySettings {
    return { ...this.displaySettings };
  }

  public updateDisplaySettings(partial: Partial<DisplaySettings>): DisplaySettings {
    const prev = this.displaySettings;
    const next = saveDisplaySettings({ ...prev, ...partial });
    this.displaySettings = next;

    if (next.resolutionScale !== prev.resolutionScale) {
      this.applyRendererSize(true);
    }
    if (next.targetFps !== prev.targetFps) {
      this.nextFrameDueMs = 0;
    }
    if (next.shadowsEnabled !== this.shadowSettings.enabled) {
      this.updateShadowSettings({ enabled: next.shadowsEnabled });
    } else if (this.paused) {
      this.renderer.render(this.scene, this.camera);
    }
    return { ...this.displaySettings };
  }

  public updateShadowSettings(partial: Partial<ShadowSettings>): ShadowSettings {
    const next = sanitizeShadowSettings({ ...this.shadowSettings, ...partial });
    this.shadowSettings = next;
    saveShadowSettings(next);
    this.applyShadowSettingsToEngine(true);
    this.updateShadowCameraAndBias(true);
    this.syncBallAndCamera(0.016, true);
    this.renderer.shadowMap.needsUpdate = true;
    this.renderer.render(this.scene, this.camera);
    return { ...this.shadowSettings };
  }

  private markAllShadowMaterialsDirty(): void {
    this.terrainMatBundle.material.needsUpdate = true;
    this.propsAsset.markShadowMaterialsDirty();
    this.aiBalls.markShadowMaterialsDirty();
    this.ballAsset.group.traverse((obj) => {
      if (obj instanceof THREE.Mesh && obj.material instanceof THREE.Material) {
        obj.material.needsUpdate = true;
      }
    });
    for (const rp of this.remotePlayers.values()) {
      rp.mat.needsUpdate = true;
    }
  }

  private applyShadowSettingsToEngine(force = false): void {
    const s = this.shadowSettings;
    const eff = computeEffectiveShadowState(this.visualBallRadius * 2, s);
    const maskKey = `${eff.tierIndex}|${eff.anyCastShadow ? 1 : 0}|${eff.planetReceive ? 1 : 0}|${eff.selfBall ? 1 : 0}|${eff.otherBalls ? 1 : 0}|${eff.props ? 1 : 0}|${eff.plants ? 1 : 0}|${eff.contactSelf ? 1 : 0}|${eff.contactOtherBalls ? 1 : 0}|${s.contactOpacity.toFixed(2)}`;

    if (force || this.currentShadowMapType !== s.mapType) {
      this.currentShadowMapType = s.mapType;
      this.renderer.shadowMap.type = this.toThreeShadowType(s.mapType);
      this.markAllShadowMaterialsDirty();
    }

    if (force || this.currentShadowMapSize !== s.mapSize) {
      this.currentShadowMapSize = s.mapSize;
      if (this.sunLight.shadow.map) {
        this.sunLight.shadow.map.dispose();
        this.sunLight.shadow.map = null;
      }
      this.sunLight.shadow.mapSize.set(s.mapSize, s.mapSize);
    }

    this.renderer.shadowMap.autoUpdate = s.autoUpdate;
    if (!s.autoUpdate && force) {
      this.renderer.shadowMap.needsUpdate = true;
    }

    this.sunLight.shadow.radius = s.radius;
    this.sunLight.shadow.blurSamples = s.blurSamples;
    this.sunLight.shadow.bias = s.bias;
    this.sunLight.shadow.intensity = s.intensity;

    if (force || maskKey !== this.currentShadowMaskKey) {
      this.currentShadowMaskKey = maskKey;
      this.currentShadowTier = eff.tierIndex;

      this.propsAsset.setShadowTier(eff.plants, eff.props);
      this.aiBalls.setShadowOptions({
        castReceive: eff.otherBalls,
        contactEnabled: eff.contactOtherBalls,
        contactOpacity: Math.min(1, s.contactOpacity * 1.33),
      });

      this.ballAsset.group.traverse((obj) => {
        if (obj instanceof THREE.Mesh) {
          obj.castShadow = eff.selfBall;
          obj.receiveShadow = eff.selfBall;
        }
      });
      this.contactShadowMesh.visible = eff.contactSelf;

      for (const rp of this.remotePlayers.values()) {
        rp.mesh.castShadow = eff.otherBalls;
        rp.mesh.receiveShadow = eff.otherBalls;
        rp.shadowMesh.visible = rp.alive && eff.contactOtherBalls;
      }

      this.sunLight.castShadow = eff.anyCastShadow;
      this.renderer.shadowMap.enabled = eff.anyCastShadow;
      if (this.planetMesh.receiveShadow !== eff.planetReceive) {
        this.planetMesh.receiveShadow = eff.planetReceive;
        this.terrainMatBundle.material.needsUpdate = true;
      }
    }
  }

  private updateShadowCameraAndBias(force = false): void {
    const camParams = computeShadowCameraParams(this.visualBallRadius, this.shadowSettings);
    const targetNormalBias =
      this.shadowSettings.normalBias + Math.max(0, (camParams.frustumHalf - 92) * 0.00024);
    this.sunLight.shadow.normalBias = targetNormalBias;

    if (this.sunLight.castShadow) {
      if (
        force ||
        Math.abs(camParams.frustumHalf - this.shadowFrustumHalf) > 0.25 ||
        Math.abs(this.sunLight.shadow.camera.near - camParams.near) > 0.5 ||
        Math.abs(this.sunLight.shadow.camera.far - camParams.far) > 0.5
      ) {
        this.shadowFrustumHalf = camParams.frustumHalf;
        this.sunLight.shadow.camera.left = -camParams.frustumHalf;
        this.sunLight.shadow.camera.right = camParams.frustumHalf;
        this.sunLight.shadow.camera.top = camParams.frustumHalf;
        this.sunLight.shadow.camera.bottom = -camParams.frustumHalf;
        this.sunLight.shadow.camera.near = camParams.near;
        this.sunLight.shadow.camera.far = camParams.far;
        this.sunLight.shadow.camera.updateProjectionMatrix();
      }
    } else {
      this.shadowFrustumHalf = camParams.frustumHalf;
    }
  }

  private applyRendererSize(force = false): boolean {
    const rawW = this.container.clientWidth || window.innerWidth;
    const rawH = this.container.clientHeight || window.innerHeight;
    const width = Math.max(1, Math.round(rawW));
    const height = Math.max(1, Math.round(rawH));
    if (width <= 0 || height <= 0) return false;

    const maxTex = Math.max(2048, this.renderer.capabilities.maxTextureSize || 4096);
    const maxSafePr = Math.min(maxTex / width, maxTex / height);
    const pr = Math.min(this.displaySettings.resolutionScale, Math.max(0.5, maxSafePr));

    if (
      !force &&
      width === this.lastRenderWidth &&
      height === this.lastRenderHeight &&
      Math.abs(pr - this.lastRenderScale) < 1e-4
    ) {
      return false;
    }

    this.lastRenderWidth = width;
    this.lastRenderHeight = height;
    this.lastRenderScale = pr;
    this.renderer.setPixelRatio(pr);
    this.renderer.setSize(width, height, false);

    const aspect = width / height;
    this.camera.aspect = aspect;
    // In portrait mode (aspect < 1), keep horizontal view wide left-to-right without squishing shapes
    if (aspect < 1) {
      const targetHorizHalfTan = Math.tan(THREE.MathUtils.degToRad(74) * 0.5);
      const vFovRad = 2 * Math.atan(targetHorizHalfTan / Math.max(0.45, aspect));
      this.baseCameraFov = Math.min(88, Math.max(56, THREE.MathUtils.radToDeg(vFovRad)));
    } else {
      this.baseCameraFov = 56;
    }
    this.camera.fov = this.baseCameraFov;
    this.camera.updateProjectionMatrix();
    return true;
  }

  public setJoystickInput(x: number, y: number): void {
    if (this.paused) {
      this.joystickX = 0;
      this.joystickY = 0;
      return;
    }
    this.joystickX = x;
    this.joystickY = y;
  }

  public setPaused(paused: boolean): void {
    this.paused = paused;
    if (paused) {
      this.keysPressed.clear();
      this.joystickX = 0;
      this.joystickY = 0;
      this.audio.stopAndResetRolling();
    } else {
      this.lastTimeMs = performance.now();
      this.nextFrameDueMs = 0;
    }
  }

  public resetWorld(): void {
    this.elapsedSimTime = 0;
    this.visualTimeSec = 0;
    this.awaitingFirstMove = true;
    this.victoryActive = false;
    this.victoryElapsed = 0;
    this.victoryBurstAccum = 0;
    this.victoryResetFired = false;
    this.nextFrameDueMs = 0;
    this.generalTickAccum = GENERAL_UPDATE_INTERVAL_SEC;
    this.nextMeteorAt = METEOR_START_TIME_SEC;
    this.meteorSeq = 1;
    this.collisionCount = 0;
    this.smashedTreesCount = 0;
    this.lastGrowthTier = 0;
    this.sunLight.color.copy(this._sunBaseColor);
    this.camera.fov = this.baseCameraFov;
    this.camera.updateProjectionMatrix();
    this.audio.stopAndResetRolling();
    this.meteorSystem.reset();
    this.propsAsset.restoreAllObstacles();
    this.updateSunOrbit();
    const spawnState = createRandomInitialBallState(this.colliderGrid);
    this.simState = spawnState;
    this.visualBallRadius = BALL_RADIUS_UNITS;
    this.collectedOrbs = 0;
    this.ballRotQuat.identity();
    this.camForwardLocal.set(
      spawnState.forwardTan.x,
      spawnState.forwardTan.y,
      spawnState.forwardTan.z,
    );
    this.trailSystem.reset();
    this.aiBalls.spawnAll(this.colliderGrid, spawnState.dir);
    this.orbManager.resetOrbsForSolo(
      this.colliderGrid,
      spawnState.dir,
      spawnState.forwardTan,
    );
    this.syncBallAndCamera(1.0, true);
    this.runGeneralPeriodicUpdates(true);
    this.orbManager.stepVisuals(0, 0.016, this._camUnitDir, this.camDistFromCenter);
    this.aiBalls.syncMeshes(this._camUnitDir, this.camDistFromCenter);
    this.renderer.render(this.scene, this.camera);
  }

  private updateSunOrbit(): void {
    const theta = (this.elapsedSimTime / SUN_ORBIT_PERIOD_SEC) * Math.PI * 2;
    this.sunDir
      .copy(this.sunOrbitU)
      .multiplyScalar(Math.cos(theta))
      .addScaledVector(this.sunOrbitV, Math.sin(theta))
      .normalize();
    this.skyDome.setSunDir(this.sunDir);
    this.propsAsset.setSunDirection(this.sunDir);
  }

  private handleKeyDown = (e: KeyboardEvent): void => {
    const active = document.activeElement;
    if (
      active &&
      (active.tagName === 'INPUT' || active.tagName === 'TEXTAREA')
    ) {
      return;
    }
    this.keysPressed.add(e.code);
  };

  private handleKeyUp = (e: KeyboardEvent): void => {
    this.keysPressed.delete(e.code);
  };

  private handleWindowBlur = (): void => {
    this.keysPressed.clear();
    this.joystickX = 0;
    this.joystickY = 0;
  };

  private handleResize = (): void => {
    if (this.disposed) return;
    this.pendingResize = true;
    this.nextFrameDueMs = 0;
    if (this.paused && !this.isSoftwareGl) {
      cancelAnimationFrame(this.pausedResizeRaf);
      this.pausedResizeRaf = requestAnimationFrame(() => {
        if (this.disposed || !this.paused) return;
        this.pendingResize = false;
        if (this.applyRendererSize()) {
          this.renderer.render(this.scene, this.camera);
        }
      });
    }
  };

  private handleFullscreenChange = (): void => {
    if (this.disposed) return;
    this.keysPressed.clear();
    this.handleResize();
    for (let i = 0; i < this.fullscreenResizeTimers.length; i++) {
      clearTimeout(this.fullscreenResizeTimers[i]);
    }
    this.fullscreenResizeTimers.length = 0;
    this.fullscreenResizeTimers.push(
      window.setTimeout(() => this.handleResize(), 120),
      window.setTimeout(() => this.handleResize(), 280),
    );
  };

  private getEffectiveInput(): { x: number; y: number } {
    let x = this.joystickX;
    let y = this.joystickY;
    if (this.keysPressed.has('KeyA') || this.keysPressed.has('ArrowLeft')) x -= 1;
    if (this.keysPressed.has('KeyD') || this.keysPressed.has('ArrowRight')) x += 1;
    if (this.keysPressed.has('KeyW') || this.keysPressed.has('ArrowUp')) y -= 1;
    if (this.keysPressed.has('KeyS') || this.keysPressed.has('ArrowDown')) y += 1;
    const mag = Math.hypot(x, y);
    if (mag > 1) {
      x /= mag;
      y /= mag;
    }
    return { x, y };
  }

  private computeChaseBasis(): void {
    this._up.set(this.simState.dir.x, this.simState.dir.y, this.simState.dir.z).normalize();
    this._fwd
      .copy(this.camForwardLocal)
      .addScaledVector(this._up, -this.camForwardLocal.dot(this._up))
      .normalize();
    this._right.crossVectors(this._fwd, this._up).normalize();
  }

  private runGeneralPeriodicUpdates(force = false): void {
    if (force) {
      this.generalTickAccum = 0;
    }
    this.applyShadowSettingsToEngine(force);
    this.updateShadowCameraAndBias(force);

    const portraitScale = this.camera.aspect < 1 ? 0.74 + this.camera.aspect * 0.26 : 1.0;
    const camDist =
      (BASE_CAM_DISTANCE + (this.visualBallRadius - BALL_RADIUS_UNITS) * 4.2) * portraitScale;
    const localRain = this.rainSystem.getLocalIntensity();
    if (this.scene.fog instanceof THREE.FogExp2) {
      const baseFog = 0.00046 + localRain * 0.00044;
      const highAltFade = Math.max(0.24, 1 - Math.max(0, camDist - 180) / 1400);
      this.scene.fog.density = baseFog * highAltFade;
    }

    // Dynamic horizon & player-scaled prop culling every 0.2s
    this.propsAsset.updateVisibility(
      this._camUnitDir,
      this.camDistFromCenter,
      this.visualBallRadius,
    );

    // Dynamic sky dome expansion so camera stays safely inside the twilight skybox at giant sizes
    this.skyDomeScale = this.skyDome.syncScaleForCameraDistance(this.camDistFromCenter);
    const neededFar = Math.max(4200, OUTER_BLACK_SKY_RADIUS * this.skyDomeScale + 1200);
    if (Math.abs(neededFar - this.camera.far) > 50) {
      this.camera.far = neededFar;
      this.camera.updateProjectionMatrix();
    }
    this.updateSunOrbit();
    this.skyDome.update(this.elapsedSimTime);
    this.terrainMatBundle.update(this.elapsedSimTime);
  }

  private syncBallAndCamera(dt: number, snapImmediate = false): void {
    if (snapImmediate) {
      this.visualBallRadius = this.simState.ballRadius;
    } else {
      const growAlpha = 1 - Math.exp(-10 * dt);
      this.visualBallRadius += (this.simState.ballRadius - this.visualBallRadius) * growAlpha;
    }

    const dir = this.simState.dir;
    this._ballPos.set(dir.x, dir.y, dir.z).multiplyScalar(this.simState.radius);
    this.ballAsset.group.position.copy(this._ballPos);
    this.ballAsset.group.quaternion.copy(this.ballRotQuat);
    this.ballAsset.group.scale.setScalar(this.visualBallRadius);

    const groundR = terrainRadiusAt(dir.x, dir.y, dir.z);
    const surfN = terrainNormalAt(dir.x, dir.y, dir.z);
    this._surfNormal.set(surfN.x, surfN.y, surfN.z);
    this.contactShadowMesh.position
      .set(dir.x, dir.y, dir.z)
      .multiplyScalar(groundR)
      .addScaledVector(this._surfNormal, 0.03);
    this.contactShadowMesh.quaternion.setFromUnitVectors(
      this._tmpVec.set(0, 0, 1),
      this._surfNormal,
    );
    const groundedShadowScale =
      this.visualBallRadius <= 24
        ? this.visualBallRadius
        : 24 + Math.sqrt(this.visualBallRadius - 24) * 4.5;
    this.contactShadowMesh.scale.setScalar(groundedShadowScale);

    const localRain = this.rainSystem.getLocalIntensity();
    const clearance = Math.max(0, this.simState.radius - groundR - this.simState.ballRadius);
    const shadowFade = Math.max(0.15, 1 - clearance * 0.25);
    this.contactShadowMat.opacity =
      this.shadowSettings.contactOpacity * shadowFade * (1 - localRain * 0.35);

    this._up.set(dir.x, dir.y, dir.z).normalize();
    const sunElev = this.sunDir.dot(this._up);
    const camParams = computeShadowCameraParams(this.visualBallRadius, this.shadowSettings);
    const lightDist = camParams.lightDist;
    if (this.sunLight.castShadow && this.shadowSettings.texelSnap) {
      const snapped = snapShadowTargetToTexelGrid(
        this._ballPos,
        this.sunDir,
        this.shadowFrustumHalf,
        this.shadowSettings.mapSize,
      );
      this.sunLight.target.position.set(snapped.x, snapped.y, snapped.z);
    } else {
      this.sunLight.target.position.copy(this._ballPos);
    }
    this.sunLight.position
      .copy(this.sunLight.target.position)
      .addScaledVector(this.sunDir, lightDist);
    this.sunLight.target.updateMatrixWorld();

    const dayFactor = THREE.MathUtils.smoothstep(sunElev, -0.22, 0.28);
    const sunHorizonFade = THREE.MathUtils.smoothstep(sunElev, -0.14, 0.08);
    const stormSunDim = 1 - localRain * 0.26;
    const victoryWarm = this.victoryActive ? Math.min(1, this.victoryElapsed / 0.6) : 0;
    this.sunLight.color.copy(this._sunBaseColor).lerp(this._victorySunColor, victoryWarm * 0.42);
    this.sunLight.intensity =
      (0.11 + (0.34 + dayFactor * 3.05) * sunHorizonFade + victoryWarm * 0.45) * stormSunDim;
    this.ambientLight.intensity =
      (0.46 - dayFactor * 0.08 + victoryWarm * 0.08) * (1 - localRain * 0.18);
    this.hemiLight.position.copy(this._up);
    this.hemiLight.intensity =
      (0.42 + dayFactor * 0.22 + victoryWarm * 0.10) * (1 - localRain * 0.18);
    this.rimLight.position.copy(this.sunDir).multiplyScalar(-800);
    this.rimLight.intensity = 0.16 + dayFactor * 0.08 + victoryWarm * 0.12;
    this.trailSystem.setLighting(
      this.sunDir,
      this.sunLight.intensity,
      this.hemiLight.intensity,
    );

    this.computeChaseBasis();
    const orbitYaw = this.victoryActive ? this.victoryElapsed * 0.72 : 0;
    const orbitPitchLift = this.victoryActive
      ? 0.14 * Math.sin(Math.min(1, this.victoryElapsed / 1.4) * Math.PI * 0.5)
      : 0;
    const effPitch = this.camPitch + orbitPitchLift;
    const cosP = Math.cos(effPitch);
    const sinP = Math.sin(effPitch);
    // In portrait mode, pull camera subtly closer to match vertical ball scale while wider FOV expands left-to-right view
    const portraitScale = this.camera.aspect < 1 ? 0.74 + this.camera.aspect * 0.26 : 1.0;
    const victoryPullback = this.victoryActive
      ? 1.14 + 0.18 * Math.sin(Math.min(1, this.victoryElapsed / 1.8) * Math.PI * 0.5)
      : 1.0;
    const camDist =
      (BASE_CAM_DISTANCE + (this.visualBallRadius - BALL_RADIUS_UNITS) * 4.2) *
      portraitScale *
      victoryPullback;

    if (this.victoryActive) {
      const cosY = Math.cos(orbitYaw);
      const sinY = Math.sin(orbitYaw);
      this._cinFwd
        .copy(this._fwd)
        .multiplyScalar(cosY)
        .addScaledVector(this._right, sinY)
        .normalize();
    } else {
      this._cinFwd.copy(this._fwd);
    }

    this._desiredCamPos
      .copy(this._ballPos)
      .addScaledVector(this._cinFwd, -camDist * cosP)
      .addScaledVector(this._up, camDist * sinP + 1.45 * this.visualBallRadius);

    const camDistFromCenter = this._desiredCamPos.length();
    this._tmpVec.copy(this._desiredCamPos).divideScalar(camDistFromCenter || 1);
    const minSafeCamR = terrainRadiusAt(this._tmpVec.x, this._tmpVec.y, this._tmpVec.z) + 3.2;
    if (camDistFromCenter < minSafeCamR) {
      this._desiredCamPos.copy(this._tmpVec).multiplyScalar(minSafeCamR);
    }

    this._desiredLook
      .copy(this._ballPos)
      .addScaledVector(this._up, (this.victoryActive ? 1.05 : 0.9) * this.visualBallRadius)
      .addScaledVector(this._cinFwd, this.victoryActive ? 1.4 : 4.2 + (this.visualBallRadius - 1) * 1.35);

    this._camOffsetDes.subVectors(this._desiredCamPos, this._ballPos);
    const desiredOffsetLen = this._camOffsetDes.length() || camDist;

    if (snapImmediate) {
      this.camPosSmooth.copy(this._desiredCamPos);
      this.camLookSmooth.copy(this._desiredLook);
      this.camUpSmooth.copy(this._up);
      this.camDistSmooth = desiredOffsetLen;
    } else {
      // Unified spherical-offset smoothing avoids Cartesian chord lag & rubber-banding on giant turns
      const alphaCam = 1 - Math.exp(-18 * dt);
      const alphaZoom = 1 - Math.exp(-10 * dt);
      this._camOffsetCurr.subVectors(this.camPosSmooth, this._ballPos);
      const currLen = this._camOffsetCurr.length();
      if (currLen > 1e-4 && desiredOffsetLen > 1e-4) {
        this._camOffsetCurr.divideScalar(currLen);
        this._camOffsetDes.divideScalar(desiredOffsetLen);
        this._camOffsetCurr.lerp(this._camOffsetDes, alphaCam).normalize();
        this.camDistSmooth += (desiredOffsetLen - this.camDistSmooth) * alphaZoom;
        this.camPosSmooth.copy(this._ballPos).addScaledVector(this._camOffsetCurr, this.camDistSmooth);
      } else {
        this.camPosSmooth.lerp(this._desiredCamPos, alphaCam);
        this.camDistSmooth = desiredOffsetLen;
      }
      this.camLookSmooth.lerp(this._desiredLook, alphaCam);
      this.camUpSmooth.lerp(this._up, alphaCam).normalize();
    }

    this.camera.up.copy(this.camUpSmooth);
    this.camera.position.copy(this.camPosSmooth);
    this.camera.lookAt(this.camLookSmooth);

    const camLen = this.camera.position.length() || 1;
    this.camDistFromCenter = camLen;
    this._camUnitDir.x = this.camera.position.x / camLen;
    this._camUnitDir.y = this.camera.position.y / camLen;
    this._camUnitDir.z = this.camera.position.z / camLen;
  }

  private tick = (): void => {
    if (this.disposed) return;

    const now = performance.now();
    if (this.paused) {
      this.lastTimeMs = now;
      this.scheduleNextFrame();
      return;
    }

    const curW = Math.max(1, Math.round(this.container.clientWidth || window.innerWidth));
    const curH = Math.max(1, Math.round(this.container.clientHeight || window.innerHeight));
    if (
      this.pendingResize ||
      curW !== this.lastRenderWidth ||
      curH !== this.lastRenderHeight
    ) {
      this.pendingResize = false;
      this.applyRendererSize();
      this.nextFrameDueMs = 0;
    }

    if (!this.isSoftwareGl) {
      const frameIntervalMs = 1000 / this.displaySettings.targetFps;
      const gate = advanceFixedFpsGate(now, this.nextFrameDueMs, frameIntervalMs);
      if (!gate.shouldRender) {
        this.scheduleNextFrame();
        return;
      }
      this.nextFrameDueMs = gate.nextDueMs;
    }

    const rawDt = (now - this.lastTimeMs) / 1000;
    this.lastTimeMs = now;
    const frameDt = Math.min(Math.max(rawDt, 0.001), 0.05);
    const victoryClockDt = Math.min(Math.max(rawDt, 0.001), 0.25);
    const input = this.getEffectiveInput();

    if (this.victoryActive) {
      this.stepVictoryCinematic(frameDt, victoryClockDt);
      this.scheduleNextFrame();
      return;
    }

    if (this.awaitingFirstMove) {
      if (hasMovementInput(input.x, input.y)) {
        this.awaitingFirstMove = false;
        this.audio.unlock();
        if (this.multiplayerActive) {
          this.lastNetSendMs = 0;
        }
      } else {
        this.visualTimeSec += frameDt;
        this.computeChaseBasis();
        if (this.multiplayerActive) {
          this.aiBalls.interpolateServerAgents(frameDt);
          this.syncRemotePlayers(frameDt);
        }
        this.syncBallAndCamera(frameDt, false);
        this.aiBalls.syncMeshes(this._camUnitDir, this.camDistFromCenter);
        const rainRes = this.rainSystem.update(
          this.elapsedSimTime,
          frameDt,
          this.simState.dir,
          this.camera.position,
          Math.max(this.visualBallRadius, this.aiBalls.getMaxRadius()),
          this.sunDir,
        );
        this.skyDome.setRainIntensity(rainRes.localIntensity);
        this.audio.updateFrame({
          dt: frameDt,
          speed: 0,
          grounded: this.simState.grounded,
          ballRadius: this.simState.ballRadius,
          paused: this.paused,
          localRainIntensity: rainRes.localIntensity,
        });
        this.orbManager.stepVisuals(
          this.visualTimeSec,
          frameDt,
          this._camUnitDir,
          this.camDistFromCenter,
        );
        this.propsAsset.stepEffects(frameDt);
        this.generalTickAccum += frameDt;
        if (this.generalTickAccum >= GENERAL_UPDATE_INTERVAL_SEC) {
          this.generalTickAccum %= GENERAL_UPDATE_INTERVAL_SEC;
          this.runGeneralPeriodicUpdates(false);
        }
        this.renderer.render(this.scene, this.camera);
        this.scheduleNextFrame();
        return;
      }
    }

    const subSteps = Math.min(2, Math.max(1, Math.ceil(frameDt / 0.025)));
    const subDt = frameDt / subSteps;

    for (let stepIdx = 0; stepIdx < subSteps; stepIdx++) {
      this.elapsedSimTime += subDt;
      this.visualTimeSec += subDt;
      const oldDir = this.simState.dir;
      this.computeChaseBasis();
      const playerQueryRing = Math.min(4, Math.max(1, Math.ceil((this.simState.ballRadius + 24) / 56)));
      this.colliderGrid.queryNearby(this.simState.dir, this.nearbyColliders, playerQueryRing);

      this._smashedIdsScratch.length = 0;
      const stepRes = stepBallPhysics(this.simState, {
        inputX: input.x,
        inputY: input.y,
        camForwardTan: { x: this._fwd.x, y: this._fwd.y, z: this._fwd.z },
        camRightTan: { x: this._right.x, y: this._right.y, z: this._right.z },
        dt: subDt,
        nearbyColliders: this.nearbyColliders,
        outSmashedTreeIds: this._smashedIdsScratch,
        collectedOrbs: this.collectedOrbs,
      });
      this.simState = stepRes.state;
      if (stepRes.collided) {
        this.collisionCount++;
        this.audio.playObstacleBump(
          stepRes.collidedKind,
          stepRes.collidedImpactSpeed,
          this.simState.ballRadius,
        );
      }

      if (this._smashedIdsScratch.length > 0) {
        const colliders = this.propsAsset.colliders;
        for (let s = 0; s < this._smashedIdsScratch.length; s++) {
          const smashId = this._smashedIdsScratch[s];
          this.smashedTreesCount++;
          this.propsAsset.smashObstacleByColliderId(
            smashId,
            this.simState.velTan,
          );
          const col = colliders[smashId - 1];
          if (col) {
            this.audio.playObstacleSmash(col.kind, col.height, 1);
          }
        }
        if (this.multiplayerActive && this.mpCallbacks.onSmashObstacles) {
          this.mpCallbacks.onSmashObstacles(
            [...this._smashedIdsScratch],
            { ...this.simState.velTan },
          );
        }
      }

      // Player energy orb collection (per-50 diameter tiered orb requirement)
      this._collectedOrbIndicesScratch.length = 0;
      const orbsCollectedNow = this.orbManager.tryCollectForBall(
        this.simState.dir,
        this.simState.radius,
        this.simState.ballRadius,
        this.colliderGrid,
        true,
        this._collectedOrbIndicesScratch,
        this.multiplayerActive,
        this.elapsedSimTime,
      );
      if (orbsCollectedNow > 0) {
        this.lastLocalOrbCollectMs = now;
        if (this.multiplayerActive && this.mpCallbacks.onCollectOrbs) {
          this.mpCallbacks.onCollectOrbs(
            [...this._collectedOrbIndicesScratch],
            { ...this.simState.dir },
            this.simState.radius,
          );
        }
        this.collectedOrbs += orbsCollectedNow;
        const oldBallR = this.simState.ballRadius;
        const newBallR = applyOrbGrowth(oldBallR, orbsCollectedNow);
        const groundR = terrainRadiusAt(
          this.simState.dir.x,
          this.simState.dir.y,
          this.simState.dir.z,
        );
        this.simState = {
          ...this.simState,
          ballRadius: newBallR,
          radius: Math.max(this.simState.radius + (newBallR - oldBallR), groundR + newBallR),
        };
        const nextTier = Math.floor((newBallR * 2) / GROWTH_TIER_DIAMETER_STEP);
        if (nextTier > this.lastGrowthTier) {
          this.lastGrowthTier = nextTier;
          this.audio.playGrowthMilestone();
        } else {
          this.audio.playOrbCollect(newBallR);
        }
      }

      if (stepIdx === subSteps - 1) {
        const playerComp: CompetingBall = {
          id: 0,
          alive: true,
          dir: { ...this.simState.dir },
          radius: this.simState.radius,
          ballRadius: this.simState.ballRadius,
          velTan: { ...this.simState.velTan },
          collectedOrbs: this.collectedOrbs,
        };

        if (!this.multiplayerActive) {
          // Solo mode: simulate AI once per rendered frame (breaks subSteps=2 CPU spiral on PC)
          const aiOut = this.aiBalls.step(
            frameDt,
            this.elapsedSimTime,
            playerComp,
            this.colliderGrid,
            this.orbManager,
            this.meteorSystem.getActiveMeteorThreats(),
          );

        const colliders = this.propsAsset.colliders;
        for (let s = 0; s < aiOut.smashedTreeIds.length; s++) {
          const smashId = aiOut.smashedTreeIds[s];
          this.smashedTreesCount++;
          this.propsAsset.smashObstacleByColliderId(
            smashId,
            playerComp.velTan,
          );
          const col = colliders[smashId - 1];
          if (col && col.kind !== 'plant') {
            const atten = computeSphericalAudioAttenuation(this.simState.dir, col.dir, 140);
            if (atten > 0.08) {
              this.audio.playObstacleSmash(col.kind, col.height, atten * 0.75);
            }
          }
        }

        if (aiOut.playerWasEaten) {
          this.audio.playPlayerDefeated();
          this.setPaused(true);
          this.mpCallbacks.onSoloPlayerDied?.();
          break;
        } else {
          if (aiOut.playerOrbGainedFromEat > 0 || aiOut.playerChipped) {
            this.collectedOrbs = playerComp.collectedOrbs;
          }
          if (aiOut.playerAbsorbedCount > 0) {
            this.audio.playBallAbsorb(playerComp.ballRadius);
          } else if (aiOut.playerCollidedWithAI || aiOut.playerChipped) {
            const playerSpd = Math.hypot(
              playerComp.velTan.x,
              playerComp.velTan.y,
              playerComp.velTan.z,
            );
            this.audio.playBallCollision(
              Math.max(4, playerSpd),
              aiOut.playerChipped,
              playerComp.ballRadius,
              playerComp.ballRadius,
            );
          }
          if (aiOut.playerCollidedWithAI || aiOut.playerChipped || aiOut.playerOrbGainedFromEat > 0) {
            if (aiOut.playerCollidedWithAI) {
              this.collisionCount++;
            }
            const groundR = terrainRadiusAt(
              playerComp.dir.x,
              playerComp.dir.y,
              playerComp.dir.z,
            );
            const newBallR = playerComp.ballRadius;
            this.simState = {
              ...this.simState,
              dir: playerComp.dir,
              velTan: playerComp.velTan,
              ballRadius: newBallR,
              radius: Math.max(
                groundR + newBallR,
                this.simState.radius + (newBallR - this.simState.ballRadius),
              ),
            };
          }
          if (
            shouldTriggerLastBallVictory({
              playerAlive: true,
              awaitingFirstMove: this.awaitingFirstMove,
              victoryActive: this.victoryActive,
              aliveCompetitorsCount: this.aiBalls.getAliveCount(),
              wasDefeated: aiOut.playerWasEaten,
            })
          ) {
            this.enterVictoryState();
            break;
          }
        }
      } else {
        // Multiplayer mode: smooth client-side elastic push vs AI & remote players (server handles 2x eating authoritatively)
        const agents = this.aiBalls.getAgentsReadonly();
        for (let i = 0; i < agents.length; i++) {
          const ai = agents[i];
          if (!ai.alive) continue;
          const avgR = (playerComp.radius + ai.radius) * 0.5;
          const sep = playerComp.ballRadius + ai.ballRadius;
          const dot = dotVec3(playerComp.dir, ai.dir);
          if ((2 - 2 * dot) * avgR * avgR >= sep * sep) continue;
          if (canAbsorbBall(playerComp.ballRadius, ai.ballRadius) || canAbsorbBall(ai.ballRadius, playerComp.ballRadius)) {
            continue;
          }
          const copyAI: CompetingBall = {
            id: ai.id,
            alive: true,
            dir: { ...ai.dir },
            radius: ai.radius,
            ballRadius: ai.ballRadius,
            velTan: { ...ai.velTan },
            collectedOrbs: ai.collectedOrbs,
          };
          const res = resolveBallPairInteraction(playerComp, copyAI);
          if (res.collided && !res.absorbed) {
            const pSpd = Math.hypot(playerComp.velTan.x, playerComp.velTan.y, playerComp.velTan.z);
            this.audio.playBallCollision(Math.max(4, pSpd), false, playerComp.ballRadius, ai.ballRadius);
            const groundR = terrainRadiusAt(playerComp.dir.x, playerComp.dir.y, playerComp.dir.z);
            this.simState = {
              ...this.simState,
              dir: playerComp.dir,
              velTan: playerComp.velTan,
              radius: Math.max(this.simState.radius, groundR + this.simState.ballRadius),
            };
          }
        }

        for (const rp of this.remotePlayers.values()) {
          if (!rp.alive) continue;
          const avgR = (playerComp.radius + rp.radius) * 0.5;
          const sep = playerComp.ballRadius + rp.ballRadius;
          const dot = dotVec3(playerComp.dir, rp.dir);
          if ((2 - 2 * dot) * avgR * avgR >= sep * sep) continue;
          if (canAbsorbBall(playerComp.ballRadius, rp.ballRadius) || canAbsorbBall(rp.ballRadius, playerComp.ballRadius)) {
            continue;
          }
          const copyRP: CompetingBall = {
            id: 999,
            alive: true,
            dir: { ...rp.dir },
            radius: rp.radius,
            ballRadius: rp.ballRadius,
            velTan: { ...rp.velTan },
            collectedOrbs: rp.collectedOrbs,
          };
          const res = resolveBallPairInteraction(playerComp, copyRP);
          if (res.collided && !res.absorbed) {
            const pSpd = Math.hypot(playerComp.velTan.x, playerComp.velTan.y, playerComp.velTan.z);
            this.audio.playBallCollision(Math.max(4, pSpd), false, playerComp.ballRadius, rp.ballRadius);
            const groundR = terrainRadiusAt(playerComp.dir.x, playerComp.dir.y, playerComp.dir.z);
            this.simState = {
              ...this.simState,
              dir: playerComp.dir,
              velTan: playerComp.velTan,
              radius: Math.max(this.simState.radius, groundR + this.simState.ballRadius),
            };
          }
        }
      }
      }

      // Parallel-transport camera forward across spherical surface
      const transportedCamFwd = parallelTransport(
        { x: this.camForwardLocal.x, y: this.camForwardLocal.y, z: this.camForwardLocal.z },
        oldDir,
        this.simState.dir,
      );
      this.camForwardLocal.set(transportedCamFwd.x, transportedCamFwd.y, transportedCamFwd.z);

      // Auto-align camera smoothly behind the ball's movement heading
      this._up.set(this.simState.dir.x, this.simState.dir.y, this.simState.dir.z).normalize();
      const speed = Math.hypot(
        this.simState.velTan.x,
        this.simState.velTan.y,
        this.simState.velTan.z,
      );
      if (speed > 0.65) {
        this._velDir.set(
          this.simState.velTan.x / speed,
          this.simState.velTan.y / speed,
          this.simState.velTan.z / speed,
        );
        this._velDir.addScaledVector(this._up, -this._velDir.dot(this._up)).normalize();

        const dot = THREE.MathUtils.clamp(this.camForwardLocal.dot(this._velDir), -1, 1);
        const angle = Math.acos(dot);
        if (angle > 0.005) {
          this._tmpVec.crossVectors(this.camForwardLocal, this._velDir);
          const signedSign = this._tmpVec.dot(this._up) >= 0 ? 1 : -1;
          const speedFactor = Math.min(1, speed / 6.0);
          const maxStep = 2.7 * speedFactor * subDt;
          const stepAngle = Math.min(angle, maxStep) * signedSign;
          this._turnQuat.setFromAxisAngle(this._up, stepAngle);
          this.camForwardLocal.applyQuaternion(this._turnQuat).normalize();
        }
      }

      // Physical no-slip rolling rotation scaled by current ballRadius
      this._dispVec.set(stepRes.displacement.x, stepRes.displacement.y, stepRes.displacement.z);
      const dispLen = this._dispVec.length();
      if (dispLen > 1e-6) {
        this._surfNormal.set(
          stepRes.surfaceNormal.x,
          stepRes.surfaceNormal.y,
          stepRes.surfaceNormal.z,
        );
        this._rollAxis.crossVectors(this._surfNormal, this._dispVec);
        const axisLen = this._rollAxis.length();
        if (axisLen > 1e-6) {
          this._rollAxis.divideScalar(axisLen);
          const angle = dispLen / this.simState.ballRadius;
          this._deltaQuat.setFromAxisAngle(this._rollAxis, angle);
          this.ballRotQuat.premultiply(this._deltaQuat).normalize();
        }
      }

    }

    if (this.paused) {
      this.scheduleNextFrame();
      return;
    }

    if (
      this.multiplayerActive &&
      this.mpCallbacks.onSendPlayerState &&
      now - this.lastNetSendMs >= SERVER_TICK_INTERVAL_SEC * 1000
    ) {
      this.lastNetSendMs = now;
      this.mpCallbacks.onSendPlayerState({
        epoch: this.playerEpoch,
        dir: { ...this.simState.dir },
        radius: this.simState.radius,
        velTan: { ...this.simState.velTan },
        forwardTan: { ...this.simState.forwardTan },
      });
    }

    this.trailSystem.update(
      this.elapsedSimTime,
      frameDt,
      this.simState.dir,
      this.simState.velTan,
      this.simState.grounded,
      this.simState.ballRadius,
    );

    // Solo 5-minute+ sky meteor strike scheduler & impact resolution
    if (!this.multiplayerActive) {
      while (this.elapsedSimTime >= this.nextMeteorAt) {
        const maxR = Math.max(BALL_RADIUS_UNITS, this.simState.ballRadius, this.aiBalls.getMaxRadius());
        const targetDir = pickSafeMeteorTargetDir(
          [{ dir: this.simState.dir, ballRadius: this.simState.ballRadius }],
          maxR,
        );
        const startPos = computeMeteorSkyStartPos(targetDir, maxR);
        this.meteorSystem.spawnMeteor(
          this.meteorSeq++,
          targetDir,
          maxR,
          METEOR_FALL_DURATION_SEC,
          startPos,
          false,
        );
        const spawnAtten = computeSphericalAudioAttenuation(this.simState.dir, targetDir, 460);
        this.audio.playMeteorSpawn(spawnAtten);
        this.nextMeteorAt += METEOR_INTERVAL_SEC;
      }
    }

    const meteorImpacts = this.meteorSystem.update(frameDt, this.elapsedSimTime);
    if (!this.multiplayerActive && meteorImpacts.length > 0) {
      for (let m = 0; m < meteorImpacts.length; m++) {
        const imp = meteorImpacts[m];
        const blastQueryRing = Math.min(4, Math.max(1, Math.ceil((imp.meteorRadius * 1.3 + 20) / 56)));
        this.colliderGrid.queryNearby(imp.targetDir, this.nearbyColliders, blastQueryRing);
        for (let c = 0; c < this.nearbyColliders.length; c++) {
          const obs = this.nearbyColliders[c];
          if (obs.destroyed) continue;
          if (isInsideMeteorBlast(imp.targetDir, obs.dir, imp.meteorRadius * 1.15 + obs.radius * 0.5)) {
            obs.destroyed = true;
            this.smashedTreesCount++;
            this.propsAsset.smashObstacleByColliderId(obs.id, imp.targetDir);
          }
        }
        this.aiBalls.applyMeteorImpact(imp.targetDir, imp.meteorRadius);
        let hitSelf = false;
        if (
          isInsideMeteorBlast(
            imp.targetDir,
            this.simState.dir,
            imp.meteorRadius + this.simState.ballRadius * 0.85,
          )
        ) {
          const pComp: CompetingBall = {
            id: 0,
            alive: true,
            dir: { ...this.simState.dir },
            radius: this.simState.radius,
            ballRadius: this.simState.ballRadius,
            velTan: { ...this.simState.velTan },
            collectedOrbs: this.collectedOrbs,
          };
          if (halveBallDiameter(pComp)) {
            hitSelf = true;
            this.collectedOrbs = pComp.collectedOrbs;
            const groundR = terrainRadiusAt(this.simState.dir.x, this.simState.dir.y, this.simState.dir.z);
            this.simState = {
              ...this.simState,
              ballRadius: pComp.ballRadius,
              radius: groundR + pComp.ballRadius,
            };
          }
        }
        const impAtten = computeSphericalAudioAttenuation(this.simState.dir, imp.targetDir, 520);
        this.audio.playMeteorImpact(impAtten, hitSelf);
      }
    }

    this.computeChaseBasis();
    let maxBallRadius = Math.max(this.visualBallRadius, this.aiBalls.getMaxRadius());
    if (this.multiplayerActive) {
      this.aiBalls.interpolateServerAgents(frameDt);
      for (const rp of this.remotePlayers.values()) {
        if (rp.alive && rp.ballRadius > maxBallRadius) {
          maxBallRadius = rp.ballRadius;
        }
      }
      this.syncRemotePlayers(frameDt);
    }

    this.syncBallAndCamera(frameDt, false);

    this.aiBalls.syncMeshes(this._camUnitDir, this.camDistFromCenter);
    const rainRes = this.rainSystem.update(
      this.elapsedSimTime,
      frameDt,
      this.simState.dir,
      this.camera.position,
      maxBallRadius,
      this.sunDir,
    );
    this.skyDome.setRainIntensity(rainRes.localIntensity);
    const currentSpeed = Math.hypot(
      this.simState.velTan.x,
      this.simState.velTan.y,
      this.simState.velTan.z,
    );
    this.audio.updateFrame({
      dt: frameDt,
      speed: currentSpeed,
      grounded: this.simState.grounded,
      ballRadius: this.simState.ballRadius,
      paused: this.paused,
      localRainIntensity: rainRes.localIntensity,
    });
    this.orbManager.stepVisuals(
      this.elapsedSimTime,
      frameDt,
      this._camUnitDir,
      this.camDistFromCenter,
    );
    this.propsAsset.stepEffects(frameDt);

    this.generalTickAccum += frameDt;
    if (this.generalTickAccum >= GENERAL_UPDATE_INTERVAL_SEC) {
      this.generalTickAccum %= GENERAL_UPDATE_INTERVAL_SEC;
      this.runGeneralPeriodicUpdates(false);
    }

    this.renderer.render(this.scene, this.camera);
    this.scheduleNextFrame();
  };

  private emitVictoryCelebrationRing(ringRadiusScale = 1.0): void {
    const dir = this.simState.dir;
    const centerR = this.simState.radius;
    const bx = dir.x * centerR;
    const by = dir.y * centerR;
    const bz = dir.z * centerR;
    this.computeChaseBasis();
    const r = Math.max(2.5, this.visualBallRadius * 1.15 * ringRadiusScale);
    for (let i = 0; i < 6; i++) {
      const ang = (i / 6) * Math.PI * 2 + this.victoryElapsed * 1.7;
      const sx = bx + (this._fwd.x * Math.cos(ang) + this._right.x * Math.sin(ang)) * r;
      const sy = by + (this._fwd.y * Math.cos(ang) + this._right.y * Math.sin(ang)) * r;
      const sz = bz + (this._fwd.z * Math.cos(ang) + this._right.z * Math.sin(ang)) * r;
      this.orbManager.emitBurstSparks(sx, sy, sz, dir);
    }
  }

  private enterVictoryState(): void {
    if (this.victoryActive) return;
    this.victoryActive = true;
    this.victoryElapsed = 0;
    this.victoryBurstAccum = 0;
    this.victoryResetFired = false;
    this.keysPressed.clear();
    this.joystickX = 0;
    this.joystickY = 0;
    this.audio.playVictoryFanfare();
    this.emitVictoryCelebrationRing(1.0);
    this.mpCallbacks.onSoloVictory?.({
      diameter: this.simState.ballRadius * 2,
      orbs: this.collectedOrbs,
      elapsedTime: this.elapsedSimTime,
      durationSec: VICTORY_CINEMATIC_DURATION_SEC,
    });
  }

  private stepVictoryCinematic(frameDt: number, clockDt = frameDt): void {
    this.victoryElapsed += clockDt;
    this.visualTimeSec += frameDt;
    this.victoryBurstAccum += clockDt;

    if (this.victoryElapsed < 3.4 && this.victoryBurstAccum >= 0.44) {
      this.victoryBurstAccum = 0;
      this.emitVictoryCelebrationRing(1.05);
    }

    // Gently coast the winning ball to a smooth heroic stop along the terrain
    const oldDir = this.simState.dir;
    this.computeChaseBasis();
    const coastRes = stepBallPhysics(this.simState, {
      inputX: 0,
      inputY: 0,
      camForwardTan: { x: this._fwd.x, y: this._fwd.y, z: this._fwd.z },
      camRightTan: { x: this._right.x, y: this._right.y, z: this._right.z },
      dt: frameDt,
      nearbyColliders: [],
      collectedOrbs: this.collectedOrbs,
    });
    this.simState = {
      ...coastRes.state,
      velTan: {
        x: coastRes.state.velTan.x * Math.exp(-1.5 * frameDt),
        y: coastRes.state.velTan.y * Math.exp(-1.5 * frameDt),
        z: coastRes.state.velTan.z * Math.exp(-1.5 * frameDt),
      },
    };

    const transportedCamFwd = parallelTransport(
      { x: this.camForwardLocal.x, y: this.camForwardLocal.y, z: this.camForwardLocal.z },
      oldDir,
      this.simState.dir,
    );
    this.camForwardLocal.set(transportedCamFwd.x, transportedCamFwd.y, transportedCamFwd.z);

    this._dispVec.set(coastRes.displacement.x, coastRes.displacement.y, coastRes.displacement.z);
    const dispLen = this._dispVec.length();
    if (dispLen > 1e-6) {
      this._surfNormal.set(
        coastRes.surfaceNormal.x,
        coastRes.surfaceNormal.y,
        coastRes.surfaceNormal.z,
      );
      this._rollAxis.crossVectors(this._surfNormal, this._dispVec);
      const axisLen = this._rollAxis.length();
      if (axisLen > 1e-6) {
        this._rollAxis.divideScalar(axisLen);
        const angle = dispLen / this.simState.ballRadius;
        this._deltaQuat.setFromAxisAngle(this._rollAxis, angle);
        this.ballRotQuat.premultiply(this._deltaQuat).normalize();
      }
    }

    // Subtle cinematic FOV breath during victory showcase
    const fovPulse = Math.sin(Math.min(1, this.victoryElapsed / VICTORY_CINEMATIC_DURATION_SEC) * Math.PI);
    const targetFov = Math.max(44, this.baseCameraFov - 5.5 * fovPulse);
    if (Math.abs(this.camera.fov - targetFov) > 0.05) {
      this.camera.fov = targetFov;
      this.camera.updateProjectionMatrix();
    }

    this.trailSystem.update(
      this.elapsedSimTime,
      frameDt,
      this.simState.dir,
      this.simState.velTan,
      this.simState.grounded,
      this.simState.ballRadius,
    );
    this.syncBallAndCamera(frameDt, false);
    this.aiBalls.syncMeshes(this._camUnitDir, this.camDistFromCenter);
    const rainRes = this.rainSystem.update(
      this.elapsedSimTime,
      frameDt,
      this.simState.dir,
      this.camera.position,
      this.visualBallRadius,
      this.sunDir,
    );
    this.skyDome.setRainIntensity(rainRes.localIntensity);
    this.audio.updateFrame({
      dt: frameDt,
      speed: 0,
      grounded: this.simState.grounded,
      ballRadius: this.simState.ballRadius,
      paused: this.paused,
      localRainIntensity: rainRes.localIntensity,
    });
    this.orbManager.stepVisuals(
      this.visualTimeSec,
      frameDt,
      this._camUnitDir,
      this.camDistFromCenter,
    );
    this.propsAsset.stepEffects(frameDt);
    this.generalTickAccum += frameDt;
    if (this.generalTickAccum >= GENERAL_UPDATE_INTERVAL_SEC) {
      this.generalTickAccum %= GENERAL_UPDATE_INTERVAL_SEC;
      this.runGeneralPeriodicUpdates(false);
    }
    this.renderer.render(this.scene, this.camera);

    if (this.victoryElapsed >= VICTORY_CINEMATIC_DURATION_SEC && !this.victoryResetFired) {
      this.victoryResetFired = true;
      this.victoryActive = false;
      this.mpCallbacks.onSoloVictoryReset?.();
    }
  }

  private scheduleNextFrame(): void {
    if (this.disposed) return;
    if (this.isSoftwareGl) {
      if (this.paused) {
        this.frameId = window.setTimeout(this.tick, 80);
        return;
      }
      const gl = this.renderer.getContext() as WebGL2RenderingContext;
      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      gl.flush();
      const poll = () => {
        if (this.disposed) {
          if (sync) gl.deleteSync(sync);
          return;
        }
        const state = sync && gl.getSyncParameter(sync, gl.SYNC_STATUS);
        if (state === gl.UNSIGNALED) {
          this.frameId = window.setTimeout(poll, 5);
        } else {
          if (sync) gl.deleteSync(sync);
          this.frameId = window.setTimeout(this.tick, 80);
        }
      };
      this.frameId = window.setTimeout(poll, 5);
    } else {
      this.frameId = requestAnimationFrame(this.tick);
    }
  }

  public dispose(): void {
    this.disposed = true;
    if (this.growthBoostTimer !== null) {
      clearInterval(this.growthBoostTimer);
      this.growthBoostTimer = null;
    }
    cancelAnimationFrame(this.frameId);
    cancelAnimationFrame(this.pausedResizeRaf);
    clearTimeout(this.frameId);
    for (let i = 0; i < this.fullscreenResizeTimers.length; i++) {
      clearTimeout(this.fullscreenResizeTimers[i]);
    }
    this.fullscreenResizeTimers.length = 0;
    this.resizeObserver.disconnect();
    window.removeEventListener('keydown', this.handleKeyDown);
    window.removeEventListener('keyup', this.handleKeyUp);
    window.removeEventListener('blur', this.handleWindowBlur);
    window.removeEventListener('resize', this.handleResize);
    document.removeEventListener('fullscreenchange', this.handleFullscreenChange);
    const dbgWin = window as unknown as {
      __WORLD_SNAPSHOT__?: () => WorldSnapshot;
      __WORLD_SET_RAIN__?: (intensity: number | null) => void;
      __WORLD_SET_RADIUS__?: (r: number) => void;
      __WORLD_SET_TIME__?: (t: number) => void;
      __WORLD_TRIGGER_METEOR__?: (aheadOfPlayer?: boolean) => void;
      __WORLD_SPAWN_PREDATOR__?: () => void;
      __WORLD_TELEPORT_DIR__?: (dir: Vec3) => void;
      __WORLD_TRIGGER_EASTER_EGG__?: () => void;
      __WORLD_FORCE_VICTORY__?: () => void;
      __WORLD_DEBUG__?: () => Record<string, unknown>;
    };
    delete dbgWin.__WORLD_SNAPSHOT__;
    delete dbgWin.__WORLD_SET_RAIN__;
    delete dbgWin.__WORLD_SET_RADIUS__;
    delete dbgWin.__WORLD_SET_TIME__;
    delete dbgWin.__WORLD_TRIGGER_METEOR__;
    delete dbgWin.__WORLD_SPAWN_PREDATOR__;
    delete dbgWin.__WORLD_TELEPORT_DIR__;
    delete dbgWin.__WORLD_TRIGGER_EASTER_EGG__;
    delete dbgWin.__WORLD_FORCE_VICTORY__;
    delete dbgWin.__WORLD_DEBUG__;

    this.planetGeo.dispose();
    this.terrainMatBundle.dispose();
    this.skyDome.dispose();
    this.ballAsset.dispose();
    this.propsAsset.dispose();
    this.orbManager.dispose();
    this.aiBalls.dispose();
    this.clearRemotePlayers();
    this.remoteEarthTex.dispose();
    this.remoteEarthBump.dispose();
    this.remoteSphereGeo.dispose();
    this.rainSystem.dispose();
    this.meteorSystem.dispose();
    this.audio.dispose();
    this.contactShadowGeo.dispose();
    this.contactShadowMat.dispose();
    this.contactShadowTex.dispose();
    this.trailSystem.dispose();
    this.renderer.dispose();
    if (this.renderer.domElement.parentElement === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
  }
}
