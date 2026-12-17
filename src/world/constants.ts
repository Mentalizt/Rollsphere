export const PIXELS_PER_UNIT = 32;

/** Playable surface area equivalent to 2000x2000 units */
export const MAP_SIDE_UNITS = 2000;
export const MAP_AREA_UNITS_SQ = MAP_SIDE_UNITS * MAP_SIDE_UNITS; // 4,000,000 sq units

/** Sphere radius R whose surface area 4*pi*R^2 equals 2000x2000 = 4,000,000 sq units (~564.1896) */
export const PLANET_BASE_RADIUS = Math.sqrt(MAP_AREA_UNITS_SQ / (4 * Math.PI));

/** Maximum hill elevation above base sphere in world units */
export const MAX_HILL_HEIGHT = 50;

/** Initial hero ball size: 2 units height (diameter = 2, radius = 1) */
export const BALL_HEIGHT_UNITS = 2;
export const BALL_RADIUS_UNITS = BALL_HEIGHT_UNITS / 2;

/** Base growth per collected 1x1x1 energy orb: +0.5 diameter (+0.25 radius) below 100 diameter */
export const BALL_DIAMETER_GROWTH_PER_ORB = 0.5;
export const BALL_RADIUS_GROWTH_PER_ORB = BALL_DIAMETER_GROWTH_PER_ORB / 2;

/** Diameter step interval where required orbs per +0.5 diameter increases by +1 */
export const GROWTH_TIER_DIAMETER_STEP = 50;

/** Collectible energy orbs: 500 spheres of 1x1x1 units with tall vertical beams */
export const ENERGY_ORB_COUNT = 500;
export const ENERGY_ORB_DIAMETER = 1.0;
export const ENERGY_ORB_RADIUS = ENERGY_ORB_DIAMETER / 2;
export const ORB_BEAM_HEIGHT = 168;

/** Tree, Rock & Plant height bounds in world units */
export const TREE_MIN_HEIGHT = 5;
export const TREE_MAX_HEIGHT = 50;
export const ROCK_MIN_HEIGHT = 5;
export const ROCK_MAX_HEIGHT = 50;
export const PLANT_MIN_HEIGHT = 0.5;
export const PLANT_MAX_HEIGHT = 4.0;

/** Ball can smash trees at >= 2x height and rocks/mountains at >= 2.5x height */
export const TREE_SMASH_HEIGHT_RATIO = 2;
export const ROCK_SMASH_HEIGHT_RATIO = 2.5;
export const OBSTACLE_SMASH_HEIGHT_RATIO = 2.5;

/** Speed boost gained per collected orb: +0.1 units/sec */
export const SPEED_BOOST_PER_ORB = 0.1;

/** 50 autonomous AI competitor balls that collect orbs, grow, and absorb smaller balls */
export const AI_BALL_COUNT = 50;
export const ABSORB_MIN_SIZE_RATIO = 2.0;

/** Shadow map resolution (512x512) */
export const SHADOW_MAP_SIZE = 512;

/** Base sky dome radius */
export const SKY_PRIMARY_RADIUS = 1350;

/** Sun completes a full orbit around the planet in 5 minutes (300s) */
export const SUN_ORBIT_PERIOD_SEC = 300;

/** Base chase camera distance */
export const BASE_CAM_DISTANCE = 29.0;

/** Floating dynamic joystick: 2x2 units = 64x64 px */
export const JOYSTICK_SIZE_UNITS = 2;
export const JOYSTICK_SIZE_PX = JOYSTICK_SIZE_UNITS * PIXELS_PER_UNIT; // 64px

/** Temporary ground track fade lifetime in seconds (reduced to 1/3) */
export const TRAIL_LIFETIME_SEC = 16 / 3;

/** Periodic non-render update & multiplayer server room tick cadence (0.10s) */
export const GENERAL_UPDATE_INTERVAL_SEC = 0.10;
export const SERVER_TICK_INTERVAL_SEC = 0.10;

/** Ball-vs-ball comparable collision diameter reduction (0.5s pair cooldown) */
export const BALL_COLLISION_CHIP_COOLDOWN_SEC = 0.5;
export const BALL_COLLISION_BIG_LOSS_DIAM = 0.5;
export const BALL_COLLISION_SMALL_LOSS_DIAM = 2.0;

/** Sky meteor shower configuration starting after 5 minutes (300s) every 5s */
export const METEOR_START_TIME_SEC = 300;
export const METEOR_INTERVAL_SEC = 5.0;
export const METEOR_SKY_ALTITUDE_MULTIPLIER = 3;
export const METEOR_FALL_DURATION_SEC = 2.2;
export const METEOR_PLAYER_SAFE_MARGIN = 75.0;

/** Locked simulation/render frame rate target (60 FPS) */
export const TARGET_FPS = 60;
export const TARGET_FRAME_INTERVAL_MS = 1000 / TARGET_FPS;
