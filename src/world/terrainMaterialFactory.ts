import * as THREE from 'three';
import { PLANET_BASE_RADIUS } from './constants';
import {
  createDesertTexture,
  createGrassTexture,
  createRockTexture,
  createSnowTexture,
} from './proceduralTextures';

export interface TerrainMaterialBundle {
  material: THREE.MeshStandardMaterial;
  update: (elapsedTime: number) => void;
  dispose: () => void;
}

/**
 * Builds a triplanar PBR biome material blending 64x64 Grass, Snow, Desert,
 * and Rock textures with equal multi-scale elevation shading and dFdx/dFdy
 * micro-relief normal perturbation across all three biomes.
 */
export function buildBiomeTerrainMaterial(
  maxAnisotropy = 1,
): TerrainMaterialBundle {
  const aniso = Math.max(1, Math.min(1, maxAnisotropy));
  const grassMap = createGrassTexture(aniso);
  const snowMap = createSnowTexture(aniso);
  const desertMap = createDesertTexture(aniso);
  const rockMap = createRockTexture(aniso);

  const material = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.90,
    metalness: 0.02,
    envMapIntensity: 0.08,
  });

  let shaderRef: { uniforms: Record<string, THREE.IUniform> } | null = null;

  material.onBeforeCompile = (shader) => {
    shader.uniforms.uBaseRadius = { value: PLANET_BASE_RADIUS };
    shader.uniforms.uGrassMap = { value: grassMap };
    shader.uniforms.uSnowMap = { value: snowMap };
    shader.uniforms.uDesertMap = { value: desertMap };
    shader.uniforms.uRockMap = { value: rockMap };
    shaderRef = shader;

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
         attribute vec3 aBiome;
         varying vec3 vBiome;
         varying vec3 vTerrainWorldPos;
         varying vec3 vTerrainWorldNormal;`,
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
         vBiome = aBiome;
         vTerrainWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;
         vTerrainWorldNormal = normalize(mat3(modelMatrix) * objectNormal);`,
      );

    const extraCommon = `
      uniform float uBaseRadius;
      uniform sampler2D uGrassMap;
      uniform sampler2D uSnowMap;
      uniform sampler2D uDesertMap;
      uniform sampler2D uRockMap;
      varying vec3 vBiome;
      varying vec3 vTerrainWorldPos;
      varying vec3 vTerrainWorldNormal;

      vec3 triplanarSample(sampler2D tex, vec3 wp, vec3 blendW, float scale) {
        vec3 col = vec3(0.0);
        if (blendW.x > 0.001) col += texture2D(tex, wp.yz * scale).rgb * blendW.x;
        if (blendW.y > 0.001) col += texture2D(tex, wp.xz * scale).rgb * blendW.y;
        if (blendW.z > 0.001) col += texture2D(tex, wp.xy * scale).rgb * blendW.z;
        return col;
      }

      // Dual-scale triplanar sampling eliminates tiling repetition across 2000x2000 terrain
      vec3 multiScaleTriplanar(sampler2D tex, vec3 wp, vec3 blendW, float fineScale, float macroScale) {
        vec3 fine = triplanarSample(tex, wp, blendW, fineScale);
        vec3 macro = triplanarSample(tex, wp + vec3(19.3, 7.1, 13.7), blendW, macroScale);
        return mix(fine, macro, 0.34);
      }

      // View-space surface normal perturbation for crisp sunlit 3D micro-modeling across Grass, Snow & Desert
      vec3 perturbTerrainMicroNormal(vec3 surfPos, vec3 surfNorm, float h, float bumpAmt) {
        vec3 dPosX = dFdx(surfPos);
        vec3 dPosY = dFdy(surfPos);
        float dHx = dFdx(h) * bumpAmt;
        float dHy = dFdy(h) * bumpAmt;
        vec3 r1 = cross(dPosY, surfNorm);
        vec3 r2 = cross(surfNorm, dPosX);
        float det = dot(dPosX, r1);
        if (abs(det) < 1e-8) return surfNorm;
        vec3 surfGrad = sign(det) * (dHx * r1 + dHy * r2);
        return normalize(abs(det) * surfNorm - surfGrad);
      }
    `;

    const colorInjection = `
      #include <color_fragment>
      vec3 wNorm = normalize(vTerrainWorldNormal);
      vec3 nAbs = wNorm * wNorm;
      nAbs *= nAbs;
      vec3 nSum = max(vec3(0.0), nAbs / max(0.0001, nAbs.x + nAbs.y + nAbs.z) - 0.02);
      vec3 blendW = nSum / max(0.0001, nSum.x + nSum.y + nSum.z);

      vec3 wp = vTerrainWorldPos;
      float tElev = length(wp) - uBaseRadius;
      vec3 tDir = normalize(wp);

      // Normalize biome weights with subtle organic edge jitter
      float edgeNoise = sin(wp.x * 0.08 + wp.z * 0.07) * cos(wp.y * 0.09) * 0.06;
      float wGrass = max(0.0, vBiome.x + edgeNoise);
      float wSnow = max(0.0, vBiome.y - edgeNoise * 0.5);
      float wDesert = max(0.0, vBiome.z - edgeNoise * 0.5);
      float wSum = max(0.001, wGrass + wSnow + wDesert);
      wGrass /= wSum;
      wSnow /= wSum;
      wDesert /= wSum;

      // Equal valley-to-ridge elevation modeling across Grass, Snow, and Desert
      float elevNorm = clamp(tElev / 50.0, 0.0, 1.0);
      float elevScale = mix(0.86, 1.08, elevNorm);

      // Skip zero-weight triplanar biome fetches (cuts per-pixel texture2D lookups up to 4x on PC)
      vec3 biomeCol = vec3(0.0);
      if (wGrass > 0.005) {
        biomeCol += multiScaleTriplanar(uGrassMap, wp, blendW, 0.135, 0.032) * vec3(0.84, 0.94, 0.80) * elevScale * wGrass;
      }
      if (wSnow > 0.005) {
        biomeCol += multiScaleTriplanar(uSnowMap, wp, blendW, 0.135, 0.032) * vec3(0.76, 0.82, 0.88) * elevScale * wSnow;
      }
      if (wDesert > 0.005) {
        biomeCol += multiScaleTriplanar(uDesertMap, wp, blendW, 0.135, 0.032) * vec3(0.88, 0.82, 0.74) * elevScale * wDesert;
      }

      // Steep cliff strata blend on steeper hillsides
      float cosSlope = clamp(dot(wNorm, tDir), 0.0, 1.0);
      float rockMask = smoothstep(0.935, 0.855, cosSlope) * (1.0 - wSnow * 0.45);
      if (rockMask > 0.005) {
        vec3 rockTex = multiScaleTriplanar(uRockMap, wp, blendW, 0.092, 0.024);
        biomeCol = mix(biomeCol, rockTex * mix(0.88, 1.12, wDesert), rockMask * 0.72);
      }

      // Derive micro-height field from biome luminance for 3D bump relief under sun & shadows
      float microRelief = dot(biomeCol, vec3(0.30, 0.58, 0.12));

      diffuseColor.rgb = biomeCol;
    `;

    const normalInjection = `
      #include <normal_fragment_maps>
      normal = perturbTerrainMicroNormal(-vViewPosition, normal, microRelief, 0.24);
    `;

    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>\n${extraCommon}`)
      .replace('#include <color_fragment>', colorInjection)
      .replace('#include <normal_fragment_maps>', normalInjection);
  };

  return {
    material,
    update: (_elapsedTime: number) => {
      void shaderRef;
    },
    dispose: () => {
      material.dispose();
      grassMap.dispose();
      snowMap.dispose();
      desertMap.dispose();
      rockMap.dispose();
    },
  };
}
