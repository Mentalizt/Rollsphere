import * as THREE from 'three';
import { PLANET_BASE_RADIUS, SKY_PRIMARY_RADIUS } from './constants';
import { getSkyDomeRenderConfig } from './performanceSettings';
import { computeDynamicSkyDomeScale } from './terrainMath';

export const OUTER_BLACK_SKY_RADIUS =
  SKY_PRIMARY_RADIUS + (SKY_PRIMARY_RADIUS - PLANET_BASE_RADIUS);

/**
 * Dark twilight curved-wind sky dome with orbiting sun corona, twilight stars,
 * plain black outer sky dome behind it, and dynamic sky dome expansion so even
 * gigantic balls keep the camera comfortably inside the atmosphere.
 */
export class ProceduralSkyDome {
  public readonly group = new THREE.Group();
  public readonly mesh: THREE.Mesh;
  public readonly outerBlackMesh: THREE.Mesh;

  private readonly geometry: THREE.SphereGeometry;
  private readonly material: THREE.ShaderMaterial;
  private readonly outerGeometry: THREE.SphereGeometry;
  private readonly outerMaterial: THREE.MeshBasicMaterial;
  private currentScale = 1.0;

  constructor() {
    const cfg = getSkyDomeRenderConfig();
    this.geometry = new THREE.SphereGeometry(SKY_PRIMARY_RADIUS, 48, 32);
    this.material = new THREE.ShaderMaterial({
      side: THREE.BackSide,
      transparent: cfg.transparent,
      depthWrite: false,
      fog: false,
      uniforms: {
        uTime: { value: 0 },
        uTopColor: { value: new THREE.Color(0x010507) },
        uMidColor: { value: new THREE.Color(0x05161a) },
        uHorizonColor: { value: new THREE.Color(0x0a2226) },
        uWindTint: { value: new THREE.Color(0x6ee7b7) },
        uSunDir: { value: new THREE.Vector3(0.76, -0.24, 0.6).normalize() },
        uRain: { value: 0 },
        uOpacityMul: { value: cfg.opacityMul },
        uAlpha: { value: cfg.alphaValue },
      },
      vertexShader: `
        varying vec3 vWorldDir;
        void main() {
          vWorldDir = normalize(position);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: `
        uniform float uTime;
        uniform vec3 uTopColor;
        uniform vec3 uMidColor;
        uniform vec3 uHorizonColor;
        uniform vec3 uWindTint;
        uniform vec3 uSunDir;
        uniform float uRain;
        uniform float uOpacityMul;
        uniform float uAlpha;
        varying vec3 vWorldDir;

        float hash21(vec2 p) {
          p = fract(p * vec2(123.34, 456.21));
          p += dot(p, p + 45.32);
          return fract(p.x * p.y);
        }

        float curvedWindLayer(
          vec3 d,
          float az,
          float lat,
          float latFreq,
          float azWarpInt,
          float speed,
          float phaseOffset,
          float t
        ) {
          float poleFade = smoothstep(0.97, 0.68, abs(d.y));
          float curveWarp =
            0.34 * sin(az * azWarpInt + t * 0.24 + phaseOffset) +
            0.18 * cos(az * (azWarpInt + 1.0) - t * 0.17 + phaseOffset * 1.7);

          float ribbonField = sin(lat * latFreq + curveWarp);
          float thinRibbon = pow(max(0.0, 1.0 - abs(ribbonField) * 7.5), 2.4);

          float flow = 0.5 + 0.5 * sin(az * (azWarpInt * 2.0) - t * speed + lat * 3.0 + phaseOffset);
          float shimmer = smoothstep(0.18, 0.92, flow);

          return thinRibbon * shimmer * poleFade;
        }

        void main() {
          vec3 d = normalize(vWorldDir);
          float h = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);

          vec3 col = mix(uHorizonColor, uMidColor, smoothstep(0.24, 0.64, h));
          col = mix(col, uTopColor, smoothstep(0.60, 0.98, h));
          vec3 stormTint = vec3(0.025, 0.065, 0.095);
          col = mix(col, stormTint, uRain * 0.62);

          float sunVis = 1.0 - uRain * 0.72;
          float sunDot = max(0.0, dot(d, normalize(uSunDir)));
          col += vec3(0.45, 0.36, 0.22) * pow(sunDot, 12.0) * 0.45 * sunVis;
          col += vec3(0.95, 0.76, 0.44) * pow(sunDot, 64.0) * 0.65 * sunVis;
          col += vec3(1.00, 0.97, 0.88) * smoothstep(0.9980, 0.9996, sunDot) * 1.25 * sunVis;

          float az = atan(d.x, d.z);
          float lat = asin(clamp(d.y, -1.0, 1.0));
          float t = uTime;

          float w1 = curvedWindLayer(d, az, lat, 11.0, 2.0, 1.35, 0.4, t);
          float w2 = curvedWindLayer(d, az, lat, 17.0, 3.0, 1.75, 2.1, t);
          float w3 = curvedWindLayer(d, az, lat, 25.0, 4.0, 2.15, 4.3, t);

          vec3 windGlow = mix(uWindTint, vec3(0.86, 0.99, 0.95), 0.40);
          float totalWind = w1 * 0.56 + w2 * 0.42 + w3 * 0.30;
          col += windGlow * totalWind * (0.62 + uRain * 0.18);

          float mist = (0.5 + 0.5 * sin(az * 2.0 + lat * 3.0 - t * 0.35)) * smoothstep(0.95, 0.35, abs(d.y));
          col += uWindTint * mist * (0.055 + uRain * 0.045);

          vec3 starGrid = d * 95.0;
          vec3 starCell = floor(starGrid);
          vec3 starLocal = fract(starGrid) - 0.5;
          float sHash = hash21(starCell.xy + starCell.z * 37.0);
          float starDist = length(starLocal);
          float roundStar = smoothstep(0.24, 0.04, starDist) * step(0.986, sHash);
          float twinkle = 0.55 + 0.45 * sin(t * 2.6 + sHash * 42.0);
          col += vec3(0.75, 0.94, 0.92) * roundStar * twinkle * 0.55 * (1.0 - uRain * 0.88);

          gl_FragColor = vec4(col * uOpacityMul, uAlpha);
        }
      `,
    });

    this.mesh = new THREE.Mesh(this.geometry, this.material);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = cfg.renderOrder;
    this.mesh.matrixAutoUpdate = false;
    this.group.add(this.mesh);

    // Outer plain black sky dome scaling dynamically along with the main dome
    this.outerGeometry = new THREE.SphereGeometry(OUTER_BLACK_SKY_RADIUS, 32, 20);
    this.outerMaterial = new THREE.MeshBasicMaterial({
      color: 0x000000,
      side: THREE.BackSide,
      depthWrite: false,
      fog: false,
    });
    this.outerBlackMesh = new THREE.Mesh(this.outerGeometry, this.outerMaterial);
    this.outerBlackMesh.frustumCulled = false;
    this.outerBlackMesh.renderOrder = -2;
    this.outerBlackMesh.visible = cfg.outerBlackVisible;
    this.outerBlackMesh.matrixAutoUpdate = false;
    this.group.add(this.outerBlackMesh);
  }

  public setSunDir(dir: THREE.Vector3): void {
    this.material.uniforms.uSunDir.value.copy(dir).normalize();
  }

  public setRainIntensity(rain: number): void {
    this.material.uniforms.uRain.value = rain;
  }

  /**
   * Expands both sky domes seamlessly when the camera retreats beyond 72% of base radius.
   * Returns current scale factor so the renderer can keep camera.far beyond outerBlackMesh.
   */
  public syncScaleForCameraDistance(camDistFromCenter: number): number {
    const nextScale = computeDynamicSkyDomeScale(camDistFromCenter, SKY_PRIMARY_RADIUS);
    if (Math.abs(nextScale - this.currentScale) > 0.002) {
      this.currentScale = nextScale;
      this.group.scale.setScalar(nextScale);
    }
    return this.currentScale;
  }

  public update(elapsedTime: number): void {
    this.material.uniforms.uTime.value = elapsedTime;
  }

  public dispose(): void {
    this.geometry.dispose();
    this.material.dispose();
    this.outerGeometry.dispose();
    this.outerMaterial.dispose();
  }
}
