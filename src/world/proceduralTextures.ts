import * as THREE from 'three';

export const PROCEDURAL_TEXTURE_SIZE = 64;
export const HERO_BALL_TEXTURE_SIZE = 512;

function seededRandom(seed: number): () => number {
  let s = seed % 2147483647;
  if (s <= 0) s += 2147483646;
  return () => {
    s = (s * 16807) % 2147483647;
    return (s - 1) / 2147483646;
  };
}

function drawWrapped(
  size: number,
  x: number,
  y: number,
  fn: (wx: number, wy: number) => void,
): void {
  const pad = Math.ceil(size * 0.45);
  for (let ox = -1; ox <= 1; ox++) {
    for (let oy = -1; oy <= 1; oy++) {
      const wx = x + ox * size;
      const wy = y + oy * size;
      if (wx >= -pad && wx <= size + pad && wy >= -pad && wy <= size + pad) {
        fn(wx, wy);
      }
    }
  }
}

function makeCanvas(size = PROCEDURAL_TEXTURE_SIZE): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  return [canvas, ctx];
}

function finalizeTileTexture(
  canvas: HTMLCanvasElement,
  anisotropy = 1,
): THREE.CanvasTexture {
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.anisotropy = anisotropy;
  tex.needsUpdate = true;
  return tex;
}

/**
 * 64x64 Grass Biome Texture (Selected Variant #1)
 */
export function createGrassTexture(anisotropy = 1): THREE.CanvasTexture {
  const size = PROCEDURAL_TEXTURE_SIZE;
  const [canvas, ctx] = makeCanvas(size);
  const rand = seededRandom(1013 + 1 * 317);

  ctx.fillStyle = '#3d6b2e';
  ctx.fillRect(0, 0, size, size);

  for (let i = 0; i < 22; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const r = 4 + rand() * 9;
    const hue = 86 + (rand() - 0.5) * 28;
    const sat = 40 + rand() * 18;
    const lum = 22 + rand() * 14;
    drawWrapped(size, x, y, (wx, wy) => {
      const g = ctx.createRadialGradient(wx, wy, 0, wx, wy, r);
      g.addColorStop(0, `hsla(${hue}, ${sat}%, ${lum}%, 0.34)`);
      g.addColorStop(1, `hsla(${hue}, ${sat}%, ${lum}%, 0)`);
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(wx, wy, r, 0, Math.PI * 2);
      ctx.fill();
    });
  }

  for (let i = 0; i < 200; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const lum = 16 + rand() * 18;
    ctx.fillStyle = `hsla(${74 + rand() * 24}, 30%, ${lum}%, 0.35)`;
    ctx.fillRect(x, y, 1.2, 1.2);
  }

  for (let i = 0; i < 420; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const len = 1.6 + rand() * 4.5;
    const lean = (rand() - 0.5) * 2.4;
    const hue = 86 + (rand() - 0.5) * 28;
    const sat = 40 + rand() * 24;
    const lum = 26 + rand() * 22;
    const alpha = 0.45 + rand() * 0.42;

    ctx.strokeStyle = `hsla(${hue}, ${sat}%, ${lum}%, ${alpha})`;
    ctx.lineWidth = 0.7 + rand() * 0.6;
    drawWrapped(size, x, y, (wx, wy) => {
      ctx.beginPath();
      ctx.moveTo(wx, wy);
      ctx.quadraticCurveTo(wx + lean * 0.4, wy - len * 0.55, wx + lean, wy - len);
      ctx.stroke();
    });
  }

  return finalizeTileTexture(canvas, anisotropy);
}

/**
 * 64x64 Snow Biome Texture (Selected Variant #7)
 */
export function createSnowTexture(anisotropy = 1): THREE.CanvasTexture {
  const size = PROCEDURAL_TEXTURE_SIZE;
  const [canvas, ctx] = makeCanvas(size);
  const rand = seededRandom(2027 + 7 * 359);
  const shadowRgba = 'rgba(164, 168, 184, 0.38)';
  const stippleColor = 'rgba(255, 252, 240, 0.78)';

  ctx.fillStyle = '#e5e7ec';
  ctx.fillRect(0, 0, size, size);

  for (let i = 0; i < 24; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const rx = 5 + rand() * 11;
    const ry = 2.5 + rand() * 5;
    const isCrest = rand() > 0.45;
    drawWrapped(size, x, y, (wx, wy) => {
      const g = ctx.createRadialGradient(wx, wy, 0, wx, wy, rx);
      if (isCrest) {
        g.addColorStop(0, 'rgba(255, 255, 255, 0.8)');
        g.addColorStop(1, 'rgba(255, 255, 255, 0)');
      } else {
        g.addColorStop(0, shadowRgba);
        g.addColorStop(1, 'rgba(116, 152, 192, 0)');
      }
      ctx.fillStyle = g;
      ctx.save();
      ctx.translate(wx, wy);
      ctx.scale(1, ry / rx);
      ctx.beginPath();
      ctx.arc(0, 0, rx, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    });
  }

  for (let i = 0; i < 32; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const len = 4 + rand() * 10;
    const dy = (rand() - 0.5) * 3.0;
    const lean = 0.3 + (rand() - 0.5) * 1.1;
    drawWrapped(size, x, y, (wx, wy) => {
      ctx.strokeStyle = shadowRgba;
      ctx.lineWidth = 0.9 + rand() * 0.8;
      ctx.beginPath();
      ctx.moveTo(wx, wy + 0.9);
      ctx.quadraticCurveTo(wx + len * 0.5, wy + lean + 0.9, wx + len, wy + dy + 0.9);
      ctx.stroke();

      ctx.strokeStyle = `rgba(255, 255, 255, ${0.55 + rand() * 0.35})`;
      ctx.lineWidth = 0.8 + rand() * 0.7;
      ctx.beginPath();
      ctx.moveTo(wx, wy);
      ctx.quadraticCurveTo(wx + len * 0.5, wy + lean, wx + len, wy + dy);
      ctx.stroke();
    });
  }

  for (let i = 0; i < 320; i++) {
    const x = rand() * size;
    const y = rand() * size;
    ctx.fillStyle = rand() > 0.38 ? 'rgba(255, 255, 255, 0.72)' : stippleColor;
    ctx.fillRect(x, y, 1.1, 1.1);
  }

  return finalizeTileTexture(canvas, anisotropy);
}

/**
 * 64x64 Desert Biome Texture (Selected Variant #6)
 */
export function createDesertTexture(anisotropy = 1): THREE.CanvasTexture {
  const size = PROCEDURAL_TEXTURE_SIZE;
  const [canvas, ctx] = makeCanvas(size);
  const rand = seededRandom(3041 + 6 * 397);

  ctx.fillStyle = '#b7824f';
  ctx.fillRect(0, 0, size, size);

  for (let i = 0; i < 20; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const r = 5 + rand() * 11;
    const lum = 44 + (rand() - 0.5) * 18;
    drawWrapped(size, x, y, (wx, wy) => {
      const g = ctx.createRadialGradient(wx, wy, 0, wx, wy, r);
      g.addColorStop(0, `hsla(${28 + (rand() - 0.5) * 8}, 56%, ${lum}%, 0.34)`);
      g.addColorStop(1, `hsla(28, 56%, ${lum}%, 0)`);
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(wx, wy, r, 0, Math.PI * 2);
      ctx.fill();
    });
  }

  const img = ctx.getImageData(0, 0, size, size);
  const data = img.data;
  for (let y = 0; y < size; y++) {
    const ny = (y / size) * Math.PI * 2;
    for (let x = 0; x < size; x++) {
      const nx = (x / size) * Math.PI * 2;
      const warp = Math.sin(nx * 2.0 + ny * 1.0) * 0.6 + Math.cos(nx * 3.0 - ny * 2.0) * 0.25;
      const phase = ny * 3.0 + nx * 1.0 + warp;
      const s = Math.sin(phase);
      const ridge = s + 0.38 * Math.sin(phase * 2.0 - 0.45);
      const grain = (rand() - 0.5) * 14;
      const delta = ridge * 8 + grain;
      const idx = (y * size + x) * 4;
      data[idx + 0] = Math.max(0, Math.min(255, data[idx + 0] + delta * 1.06));
      data[idx + 1] = Math.max(0, Math.min(255, data[idx + 1] + delta * 0.86));
      data[idx + 2] = Math.max(0, Math.min(255, data[idx + 2] + delta * 0.58));
    }
  }
  ctx.putImageData(img, 0, 0);

  ctx.strokeStyle = 'rgba(92, 56, 28, 0.45)';
  ctx.lineWidth = 0.8;
  for (let i = 0; i < 24; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const a = rand() * Math.PI * 2;
    const len = 6 + rand() * 10;
    drawWrapped(size, x, y, (wx, wy) => {
      ctx.beginPath();
      ctx.moveTo(wx, wy);
      ctx.lineTo(wx + Math.cos(a) * len, wy + Math.sin(a) * len);
      ctx.stroke();
    });
  }

  for (let i = 0; i < 150; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const isPebble = rand() > 0.68;
    ctx.fillStyle = isPebble
      ? rand() > 0.5
        ? 'rgba(98, 62, 30, 0.55)'
        : 'rgba(248, 224, 174, 0.55)'
      : `rgba(255, 238, 198, ${0.18 + rand() * 0.22})`;
    ctx.fillRect(x, y, isPebble ? 1.5 : 1.0, isPebble ? 1.3 : 1.0);
  }

  return finalizeTileTexture(canvas, anisotropy);
}

/**
 * 64x64 Rock & Cliff Texture (Selected Variant #1)
 */
export function createRockTexture(anisotropy = 1): THREE.CanvasTexture {
  const size = PROCEDURAL_TEXTURE_SIZE;
  const [canvas, ctx] = makeCanvas(size);
  const rand = seededRandom(4099 + 1 * 431);

  ctx.fillStyle = '#5c6066';
  ctx.fillRect(0, 0, size, size);

  for (let i = 0; i < 34; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const w = 4 + rand() * 12;
    const h = 2 + rand() * 5;
    const delta = Math.floor((rand() - 0.45) * 44);
    const r = Math.max(20, Math.min(220, 64 + delta));
    const g = Math.max(20, Math.min(220, 66 + delta));
    const b = Math.max(20, Math.min(220, 69 + delta));
    drawWrapped(size, x, y, (wx, wy) => {
      ctx.fillStyle = `rgba(${r}, ${g}, ${b}, 0.34)`;
      ctx.fillRect(wx, wy, w, h);
    });
  }

  for (let i = 0; i < 30; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const len = 6 + rand() * 15;
    ctx.strokeStyle = rand() > 0.4 ? 'rgba(26, 29, 34, 0.38)' : 'rgba(182, 188, 196, 0.25)';
    ctx.lineWidth = 0.85;
    drawWrapped(size, x, y, (wx, wy) => {
      ctx.beginPath();
      ctx.moveTo(wx, wy);
      ctx.lineTo(wx + len, wy + (rand() - 0.5) * 6 * 0.25);
      ctx.stroke();
    });
  }

  return finalizeTileTexture(canvas, anisotropy);
}

/**
 * 64x64 Tree Bark Texture (Selected Variant #1)
 */
export function createBarkTexture(anisotropy = 1): THREE.CanvasTexture {
  const size = PROCEDURAL_TEXTURE_SIZE;
  const [canvas, ctx] = makeCanvas(size);
  const rand = seededRandom(7129 + 1 * 467);

  ctx.fillStyle = '#533824';
  ctx.fillRect(0, 0, size, size);

  for (let i = 0; i < 48; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const w = 1.2 + rand() * 2.6;
    const h = 6 + rand() * 16;
    drawWrapped(size, x, y, (wx, wy) => {
      ctx.fillStyle = `hsla(24, 34%, ${14 + rand() * 18}%, 0.46)`;
      ctx.fillRect(wx, wy, w, h);
    });
  }

  for (let i = 0; i < 24; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const h = 8 + rand() * 16;
    ctx.strokeStyle = 'rgba(22, 14, 8, 0.35)';
    ctx.lineWidth = 0.8;
    drawWrapped(size, x, y, (wx, wy) => {
      ctx.beginPath();
      ctx.moveTo(wx, wy);
      ctx.lineTo(wx + (rand() - 0.5) * 2.5, wy + h);
      ctx.stroke();
    });
  }

  return finalizeTileTexture(canvas, anisotropy);
}

/**
 * 64x64 Tree Foliage Texture (Selected Variant #1)
 */
export function createFoliageTexture(anisotropy = 1): THREE.CanvasTexture {
  const size = PROCEDURAL_TEXTURE_SIZE;
  const [canvas, ctx] = makeCanvas(size);
  const rand = seededRandom(8191 + 1 * 503);

  ctx.fillStyle = '#9aa88c';
  ctx.fillRect(0, 0, size, size);

  for (let i = 0; i < 115; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const shade = 0.65 + rand() * 0.62;
    const rCol = Math.min(255, Math.floor(152 * shade));
    const gCol = Math.min(255, Math.floor(165 * shade));
    const bCol = Math.min(255, Math.floor(140 * shade));
    drawWrapped(size, x, y, (wx, wy) => {
      const rad = 1.4 + rand() * 2.6;
      ctx.fillStyle = `rgba(${rCol}, ${gCol}, ${bCol}, 0.50)`;
      ctx.beginPath();
      ctx.arc(wx, wy, rad, 0, Math.PI * 2);
      ctx.fill();
    });
  }

  return finalizeTileTexture(canvas, anisotropy);
}

/**
 * 64x64 AI & Remote Earth Ball Texture (Selected Variant #1)
 */
export function createEarthBallTexture(anisotropy = 1): THREE.CanvasTexture {
  const size = PROCEDURAL_TEXTURE_SIZE;
  const [canvas, ctx] = makeCanvas(size);
  const rand = seededRandom(5517 + 1 * 541);

  ctx.fillStyle = '#4f3723';
  ctx.fillRect(0, 0, size, size);

  for (let i = 0; i < 44; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const r = 2 + rand() * 5;
    const lum = 14 + rand() * 18;
    drawWrapped(size, x, y, (wx, wy) => {
      const g = ctx.createRadialGradient(wx, wy, 0, wx, wy, r);
      g.addColorStop(0, `hsla(24, 30%, ${lum}%, 0.52)`);
      g.addColorStop(1, 'transparent');
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(wx, wy, r, 0, Math.PI * 2);
      ctx.fill();
    });
  }

  for (let i = 0; i < 320; i++) {
    const x = rand() * size;
    const y = rand() * size;
    ctx.fillStyle =
      rand() > 0.5 ? 'rgba(154, 128, 96, 0.35)' : 'rgba(30, 19, 10, 0.45)';
    ctx.fillRect(x, y, 1, 1);
  }

  return finalizeTileTexture(canvas, anisotropy);
}

/**
 * 64x64 AI & Remote Earth Ball Bump Texture (Selected Variant #1)
 */
export function createEarthBallBumpTexture(anisotropy = 1): THREE.CanvasTexture {
  const size = PROCEDURAL_TEXTURE_SIZE;
  const [canvas, ctx] = makeCanvas(size);
  const rand = seededRandom(6631 + 1 * 283);

  ctx.fillStyle = '#808080';
  ctx.fillRect(0, 0, size, size);

  for (let i = 0; i < 36; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const r = 2 + rand() * 5.5;
    const bright = rand() > 0.45 ? 190 : 60;
    drawWrapped(size, x, y, (wx, wy) => {
      const g = ctx.createRadialGradient(wx, wy, 0, wx, wy, r);
      g.addColorStop(0, `rgba(${bright}, ${bright}, ${bright}, 0.35)`);
      g.addColorStop(1, 'transparent');
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(wx, wy, r, 0, Math.PI * 2);
      ctx.fill();
    });
  }

  for (let i = 0; i < 280; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const g = Math.floor(40 + rand() * 185);
    ctx.fillStyle = `rgba(${g}, ${g}, ${g}, 0.45)`;
    ctx.fillRect(x, y, 1, 1);
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.anisotropy = anisotropy;
  tex.needsUpdate = true;
  return tex;
}

/**
 * 64x64 soft radial contact shadow texture.
 */
export function createContactShadowTexture(): THREE.CanvasTexture {
  const size = PROCEDURAL_TEXTURE_SIZE;
  const [canvas, ctx] = makeCanvas(size);
  const grad = ctx.createRadialGradient(
    size / 2,
    size / 2,
    size * 0.08,
    size / 2,
    size / 2,
    size * 0.5,
  );
  grad.addColorStop(0, 'rgba(10, 14, 20, 0.65)');
  grad.addColorStop(0.55, 'rgba(10, 14, 20, 0.25)');
  grad.addColorStop(1, 'rgba(10, 14, 20, 0.0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 1;
  tex.needsUpdate = true;
  return tex;
}

function hash3D(ix: number, iy: number, iz: number): number {
  const n = Math.sin(ix * 127.1 + iy * 311.7 + iz * 74.7) * 43758.5453123;
  return n - Math.floor(n);
}

function noise3DSmooth(x: number, y: number, z: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fy = y - iy;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const uz = fz * fz * (3 - 2 * fz);

  const c000 = hash3D(ix, iy, iz);
  const c100 = hash3D(ix + 1, iy, iz);
  const c010 = hash3D(ix, iy + 1, iz);
  const c110 = hash3D(ix + 1, iy + 1, iz);
  const c001 = hash3D(ix, iy, iz + 1);
  const c101 = hash3D(ix + 1, iy, iz + 1);
  const c011 = hash3D(ix, iy + 1, iz + 1);
  const c111 = hash3D(ix + 1, iy + 1, iz + 1);

  const x00 = c000 + (c100 - c000) * ux;
  const x10 = c010 + (c110 - c010) * ux;
  const x01 = c001 + (c101 - c001) * ux;
  const x11 = c011 + (c111 - c011) * ux;
  const y0 = x00 + (x10 - x00) * uy;
  const y1 = x01 + (x11 - x01) * uy;
  return y0 + (y1 - y0) * uz;
}

function fbm3D(x: number, y: number, z: number): number {
  let v = 0;
  let amp = 0.54;
  let freq = 1;
  for (let o = 0; o < 4; o++) {
    v += amp * noise3DSmooth(x * freq, y * freq, z * freq);
    freq *= 2.12;
    amp *= 0.48;
  }
  return v;
}

/**
 * 512x512 PLANET EARTH SKIN for the Player Ball ONLY.
 */
export function createHeroPlayerBallTexture(anisotropy = 1): THREE.CanvasTexture {
  const size = HERO_BALL_TEXTURE_SIZE;
  const [canvas, ctx] = makeCanvas(size);
  const img = ctx.createImageData(size, size);
  const data = img.data;

  for (let py = 0; py < size; py++) {
    const v = py / (size - 1);
    const lat = (0.5 - v) * Math.PI;
    const cosLat = Math.cos(lat);
    const sinLat = Math.sin(lat);

    for (let px = 0; px < size; px++) {
      const u = px / size;
      const lon = u * Math.PI * 2;
      const nx = Math.cos(lon) * cosLat;
      const ny = sinLat;
      const nz = Math.sin(lon) * cosLat;

      const cont = fbm3D(nx * 2.1 + 3.1, ny * 2.1 + 1.4, nz * 2.1 + 5.7);
      const detail = fbm3D(nx * 6.5 + 8.2, ny * 6.5 + 4.9, nz * 6.5 + 2.3);
      const ridge = fbm3D(nx * 11.2 - 4.7, ny * 11.2 + 9.3, nz * 11.2 + 1.8);
      const elev = cont * 0.78 + detail * 0.22;

      const aridity = fbm3D(nx * 3.4 + 12.1, ny * 3.4 + 6.4, nz * 3.4 + 1.9);
      const latAbs = Math.abs(ny);

      const polarBias = Math.max(0, (latAbs - 0.52) / 0.48);
      const iceContinents =
        polarBias * 0.58 + (cont - 0.44) * 0.82 + (detail - 0.5) * 0.34 + (ridge - 0.5) * 0.18;

      let r = 0;
      let g = 0;
      let b = 0;

      if (latAbs > 0.56 && iceContinents > 0.52 && elev > 0.42) {
        const crisp = 216 + detail * 36;
        r = crisp * 0.93;
        g = crisp * 0.97;
        b = Math.min(255, crisp * 1.04);
      } else if (elev < 0.505) {
        const depth = Math.max(0, (0.505 - elev) / 0.26);
        const shallow = Math.pow(Math.max(0, 1 - depth), 2.2);
        r = 11 + shallow * 38;
        g = 46 + shallow * 116;
        b = 104 + shallow * 102;
      } else {
        const landH = (elev - 0.505) / 0.34;
        if (landH < 0.055) {
          r = 212;
          g = 195;
          b = 140;
        } else if (landH > 0.66) {
          const snowMix = Math.min(1, (landH - 0.66) / 0.18);
          r = 122 + snowMix * 124;
          g = 112 + snowMix * 136;
          b = 98 + snowMix * 154;
        } else {
          const desertWeight = Math.max(
            0,
            Math.min(1, (aridity - 0.44) * 3.1 * (1 - Math.abs(latAbs - 0.32) * 2.2)),
          );
          const forestR = 36 + detail * 42;
          const forestG = 108 + detail * 58;
          const forestB = 42 + detail * 24;

          const desertR = 196 + detail * 36;
          const desertG = 152 + detail * 28;
          const desertB = 88 + detail * 24;

          r = forestR * (1 - desertWeight) + desertR * desertWeight;
          g = forestG * (1 - desertWeight) + desertG * desertWeight;
          b = forestB * (1 - desertWeight) + desertB * desertWeight;
        }
      }

      const cloudWarp = fbm3D(nx * 2.8 + 18.0, ny * 2.8 + 3.0, nz * 2.8 + 9.0);
      const cloudNoise = fbm3D(
        nx * 4.2 + cloudWarp * 1.1,
        ny * 5.0 + 7.2,
        nz * 4.2 - cloudWarp * 0.9,
      );
      const cloudAlpha = Math.max(0, Math.min(0.68, (cloudNoise - 0.55) * 3.1));
      r = r * (1 - cloudAlpha) + 248 * cloudAlpha;
      g = g * (1 - cloudAlpha) + 252 * cloudAlpha;
      b = b * (1 - cloudAlpha) + 255 * cloudAlpha;

      const idx = (py * size + px) * 4;
      data[idx + 0] = Math.max(0, Math.min(255, r));
      data[idx + 1] = Math.max(0, Math.min(255, g));
      data[idx + 2] = Math.max(0, Math.min(255, b));
      data[idx + 3] = 255;
    }
  }

  ctx.putImageData(img, 0, 0);
  return finalizeTileTexture(canvas, anisotropy);
}

/**
 * 512x512 matching topographic relief bump map for the Planet Earth Player Ball ONLY.
 */
export function createHeroPlayerBallBumpTexture(anisotropy = 1): THREE.CanvasTexture {
  const size = HERO_BALL_TEXTURE_SIZE;
  const [canvas, ctx] = makeCanvas(size);
  const img = ctx.createImageData(size, size);
  const data = img.data;

  for (let py = 0; py < size; py++) {
    const v = py / (size - 1);
    const lat = (0.5 - v) * Math.PI;
    const cosLat = Math.cos(lat);
    const sinLat = Math.sin(lat);

    for (let px = 0; px < size; px++) {
      const u = px / size;
      const lon = u * Math.PI * 2;
      const nx = Math.cos(lon) * cosLat;
      const ny = sinLat;
      const nz = Math.sin(lon) * cosLat;

      const cont = fbm3D(nx * 2.1 + 3.1, ny * 2.1 + 1.4, nz * 2.1 + 5.7);
      const detail = fbm3D(nx * 6.5 + 8.2, ny * 6.5 + 4.9, nz * 6.5 + 2.3);
      const elev = cont * 0.78 + detail * 0.22;

      let h = 92;
      if (elev >= 0.505) {
        const landH = Math.min(1, (elev - 0.505) / 0.34);
        h = 142 + Math.pow(landH, 1.1) * 113;
      }

      const idx = (py * size + px) * 4;
      data[idx + 0] = h;
      data[idx + 1] = h;
      data[idx + 2] = h;
      data[idx + 3] = 255;
    }
  }

  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.anisotropy = anisotropy;
  tex.needsUpdate = true;
  return tex;
}
