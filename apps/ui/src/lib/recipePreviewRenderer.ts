//! Alba 离线快速渲染缩略图、6 流派 3 轴基因杂交、参考图逆向像素统计、软打样超色域评估与会话 WAL 守护。
//! 全部纯数学零外部依赖，确保 6 流派卡片在 极简态 & HyperLab 中实时显示当前活跃照片的真实渲染缩略图。

import type { GeneratedScene } from "../canvas/syntheticAssets";
import {
  cloneDefaultRecipe,
  normalizeOpticalLab,
  normalizeRecipe,
  type AiProgramSpec,
  type AiWhiteboxStep,
  type CanvasAiPin,
  type DevelopRecipe,
  type LutPresetId,
  type OpticalLabConfig,
  type SoftProofSpace,
} from "../types/alba";

export interface LookVariant {
  id: string;
  name: string;
  tagline: string;
  accent: string;
  recipe: DevelopRecipe;
}

export function buildSixLookVariants(base: DevelopRecipe): LookVariant[] {
  const mk = (
    patch: Partial<DevelopRecipe>,
    detail?: Partial<DevelopRecipe["detail"]>,
    effects?: Partial<DevelopRecipe["effects"]>,
  ): DevelopRecipe => {
    const r = cloneDefaultRecipe();
    return {
      ...r,
      ...base,
      ...patch,
      detail: { ...r.detail, ...base.detail, ...detail },
      effects: { ...r.effects, ...base.effects, ...effects },
    };
  };
  return [
    {
      id: "dawn-crisp",
      name: "晨曦通透",
      tagline: "自然柔和的高光保护 + 松林暗部层次 + 清亮微暖",
      accent: "#E2A45B",
      recipe: mk(
        {
          exposureEv: 0.25,
          contrast: 16,
          highlights: -48,
          shadows: 40,
          tempOffset: 16,
          vibrance: 26,
          toneMapper: "agx",
          lutId: "alpine-dawn",
          lutStrength: 62,
        },
        { clarity: 18, dehaze: 12, sharpening: 32 },
      ),
    },
    {
      id: "cinema-teal",
      name: "电影青橙 2383",
      tagline: "电影胶片质感 + 暗部微青 + 高光暖金",
      accent: "#5FA8D3",
      recipe: mk(
        {
          contrast: 28,
          highlights: -34,
          shadows: 20,
          tempOffset: 10,
          tintOffset: -4,
          vibrance: 18,
          toneMapper: "filmic",
          lutId: "kodak-2383",
          lutStrength: 88,
        },
        { clarity: 10, dehaze: 8 },
        { vignetteAmount: -18, grainAmount: 18 },
      ),
    },
    {
      id: "air-pastel",
      name: "日系清透空气感",
      tagline: "柔和反差 + 轻盈明度 + 克制低饱和",
      accent: "#9EC1CF",
      recipe: mk(
        {
          exposureEv: 0.48,
          contrast: -18,
          highlights: -26,
          shadows: 54,
          blacks: 16,
          tempOffset: -14,
          tintOffset: -6,
          saturation: -18,
          vibrance: 14,
          toneMapper: "sigmoid",
          lutId: "classic-chrome",
          lutStrength: 58,
        },
        { clarity: -10, texture: -8 },
      ),
    },
    {
      id: "leica-silver",
      name: "徕卡银盐黑白",
      tagline: "硬朗微反差 + 银盐颗粒 + 保护暗部层次",
      accent: "#C8C8CC",
      recipe: mk(
        {
          contrast: 44,
          highlights: -28,
          shadows: 12,
          blacks: -18,
          saturation: -100,
          toneMapper: "agx",
          lutId: "leica-mono",
          lutStrength: 96,
        },
        { clarity: 28, sharpening: 40 },
        { vignetteAmount: -22, grainAmount: 28 },
      ),
    },
    {
      id: "blue-hour",
      name: "蓝调深邃微晕",
      tagline: "冷青大气色温 + 夜景防死黑 + 柔光高光",
      accent: "#6B8FD4",
      recipe: mk(
        {
          exposureEv: -0.05,
          contrast: 22,
          highlights: -36,
          shadows: 42,
          tempOffset: -42,
          tintOffset: -8,
          vibrance: 28,
          toneMapper: "sigmoid",
          lutId: "classic-chrome",
          lutStrength: 46,
        },
        { dehaze: 14, denoiseColor: 45, denoiseLuma: 22 },
        { vignetteAmount: -14 },
      ),
    },
    {
      id: "velvia-drama",
      name: "油画浓郁风光",
      tagline: "浓郁风光色彩 + 立体暗角 + 锐利细节",
      accent: "#D97B59",
      recipe: mk(
        {
          contrast: 34,
          highlights: -42,
          shadows: 26,
          whites: 14,
          blacks: -14,
          tempOffset: 18,
          tintOffset: 8,
          vibrance: 42,
          saturation: 18,
          toneMapper: "agx",
          lutId: "velvia-deep",
          lutStrength: 82,
        },
        { clarity: 26, texture: 16, dehaze: 18, sharpening: 45 },
        { vignetteAmount: -20 },
      ),
    },
  ];
}

/** 3 轴基因杂交器（影调 Tone / 色彩 Color / 质感 Detail 完全解耦混酿） */
export function crossbreedRecipes3Axis(
  a: DevelopRecipe,
  b: DevelopRecipe,
  toneRatioA: number,
  colorRatioA: number,
  detailRatioA: number,
): DevelopRecipe {
  const mix = (x: number, y: number, w: number) => Number((x * w + y * (1 - w)).toFixed(2));
  return normalizeRecipe({
    ...cloneDefaultRecipe(),
    exposureEv: mix(a.exposureEv, b.exposureEv, toneRatioA),
    contrast: Math.round(mix(a.contrast, b.contrast, toneRatioA)),
    highlights: Math.round(mix(a.highlights, b.highlights, toneRatioA)),
    shadows: Math.round(mix(a.shadows, b.shadows, toneRatioA)),
    whites: Math.round(mix(a.whites, b.whites, toneRatioA)),
    blacks: Math.round(mix(a.blacks, b.blacks, toneRatioA)),
    tempOffset: Math.round(mix(a.tempOffset, b.tempOffset, colorRatioA)),
    tintOffset: Math.round(mix(a.tintOffset, b.tintOffset, colorRatioA)),
    vibrance: Math.round(mix(a.vibrance, b.vibrance, colorRatioA)),
    saturation: Math.round(mix(a.saturation, b.saturation, colorRatioA)),
    toneMapper: toneRatioA >= 0.5 ? a.toneMapper : b.toneMapper,
    lutId: colorRatioA >= 0.5 ? a.lutId : b.lutId,
    lutStrength: Math.round(mix(a.lutStrength, b.lutStrength, colorRatioA)),
    detail: {
      ...a.detail,
      clarity: Math.round(mix(a.detail.clarity, b.detail.clarity, detailRatioA)),
      texture: Math.round(mix(a.detail.texture, b.detail.texture, detailRatioA)),
      dehaze: Math.round(mix(a.detail.dehaze, b.detail.dehaze, detailRatioA)),
      sharpening: Math.round(mix(a.detail.sharpening, b.detail.sharpening, detailRatioA)),
      denoiseLuma: Math.round(mix(a.detail.denoiseLuma, b.detail.denoiseLuma, detailRatioA)),
      denoiseColor: Math.round(mix(a.detail.denoiseColor, b.detail.denoiseColor, detailRatioA)),
    },
    effects: {
      ...a.effects,
      vignetteAmount: Math.round(mix(a.effects.vignetteAmount, b.effects.vignetteAmount, detailRatioA)),
      grainAmount: Math.round(mix(a.effects.grainAmount, b.effects.grainAmount, detailRatioA)),
    },
  });
}

function applyLutTint(r: number, g: number, b: number, lutId: LutPresetId, strength: number): [number, number, number] {
  if (lutId === "none" || strength <= 0.001) return [r, g, b];
  const s = Math.max(0, Math.min(1, strength));
  const y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  let lr = r;
  let lg = g;
  let lb = b;
  if (lutId === "kodak-2383") {
    // 暗部微青、高光暖金
    lr = r + 0.085 * y - 0.05 * (1 - y);
    lg = g + 0.02 * (0.5 - Math.abs(y - 0.5)) + 0.015 * (1 - y);
    lb = b + 0.085 * (1 - y) - 0.06 * y;
  } else if (lutId === "alpine-dawn") {
    lr = r + 0.07 * y;
    lg = g + 0.025 * y;
    lb = b + 0.04 * (1 - y) - 0.02 * y;
  } else if (lutId === "classic-chrome") {
    const c = 0.78;
    lr = y + (r - y) * c - 0.01 * (1 - y);
    lg = y + (g - y) * c + 0.018 * (1 - y);
    lb = y + (b - y) * c + 0.032 * (1 - y);
  } else if (lutId === "velvia-deep") {
    const c = 1.32;
    lr = Math.pow(Math.max(0, y + (r - y) * c), 1.03);
    lg = Math.pow(Math.max(0, y + (g - y) * c), 1.04);
    lb = Math.pow(Math.max(0, y + (b - y) * c), 1.05);
  } else if (lutId === "leica-mono") {
    const m = Math.max(0, Math.min(1, 0.28 * r + 0.62 * g + 0.1 * b));
    const sc = m < 0.5 ? 2 * m * m : 1 - Math.pow(-2 * m + 2, 2) / 2;
    const mono = m * 0.45 + sc * 0.55;
    lr = mono;
    lg = mono;
    lb = mono;
  }
  return [
    Math.max(0, Math.min(1, r + (lr - r) * s)),
    Math.max(0, Math.min(1, g + (lg - g) * s)),
    Math.max(0, Math.min(1, b + (lb - b) * s)),
  ];
}

const SIGMOID_K = 0.82 * Math.pow(0.18, 0.35);

function srgbToLinCh(c: number): number {
  return c <= 0.04045 ? c / 12.92 : Math.pow(Math.max((c + 0.055) / 1.055, 0), 2.4);
}

function linToSrgbCh(c: number): number {
  const x = Math.max(0, Math.min(1, c));
  return x <= 0.0031308 ? x * 12.92 : 1.055 * Math.pow(Math.max(x, 1e-7), 1 / 2.4) - 0.055;
}

/** 与主 WGSL `tonemap_sigmoid` 逐像素数学一致（线性 0.18 → 0.1800） */
export function tonemapSigmoidScalar(v: number): number {
  const t = Math.pow(Math.max(v, 0), 1.35);
  return t / (t + SIGMOID_K);
}

/** 与主 WGSL `tonemap_agx` 对齐 */
export function tonemapAgxRgb(r: number, g: number, b: number): [number, number, number] {
  const ir = Math.max(0.85662717 * r + 0.09512124 * g + 0.04825159 * b, 1e-6);
  const ig = Math.max(0.13731897 * r + 0.761242 * g + 0.10143906 * b, 1e-6);
  const ib = Math.max(0.11189821 * r + 0.07679942 * g + 0.81130236 * b, 1e-6);

  const curve = (v: number) => {
    const x = Math.max(0, Math.min(1, (Math.log2(v) + 12.47393) / 16.5));
    const d = (x - 10.0 / 16.5) * 2.4;
    const limit = d < 0 ? 0.5656756 : 0.7151983;
    const y = 0.4894371 + d / Math.pow(1.0 + Math.pow(Math.abs(d) / limit, 1.5), 1.0 / 1.5);
    return Math.pow(Math.max(y, 0), 2.4);
  };

  const cr = curve(ir);
  const cg = curve(ig);
  const cb = curve(ib);

  return [
    Math.max(0, Math.min(1, 1.1271006 * cr - 0.11060664 * cg - 0.01649394 * cb)),
    Math.max(0, Math.min(1, -0.14132977 * cr + 1.1578237 * cg - 0.01649394 * cb)),
    Math.max(0, Math.min(1, -0.14132977 * cr - 0.11060664 * cg + 1.2519364 * cb)),
  ];
}

/**
 * 在 RGBA8 sRGB 缓冲上执行真实场景线性显影（曝光 2^EV、色温/色调、影调、饱和度/自然饱和度、
 * AgX/Sigmoid/Filmic 色调映射、LUT、暗角与颗粒），供风格缩略图与 Canvas2D 降级路径共用。
 */
export function developSrgbPixelBuffer(
  src: Uint8ClampedArray,
  dst: Uint8ClampedArray,
  w: number,
  h: number,
  recipe: DevelopRecipe,
): void {
  const expGain = Math.pow(2, recipe.exposureEv);
  const temp = recipe.tempOffset * 0.01;
  const tint = recipe.tintOffset * 0.01;
  const wbR = Math.pow(2, temp * 0.45 + tint * 0.18);
  const wbG = Math.pow(2, -tint * 0.26);
  const wbB = Math.pow(2, -temp * 0.48 + tint * 0.18);
  const wbNorm = 0.2126 * wbR + 0.7152 * wbG + 0.0722 * wbB;
  const con = (recipe.contrast + recipe.detail.clarity * 0.25 + recipe.detail.dehaze * 0.2) * 0.01;
  const hi = recipe.highlights * 0.01;
  const sh = recipe.shadows * 0.01;
  const wh = recipe.whites * 0.01;
  const bl = recipe.blacks * 0.01;
  const satBase = Math.max(0, 1 + recipe.saturation * 0.01);
  const vibAmt = recipe.vibrance * 0.01;
  const forceMono = recipe.saturation <= -100;
  const lutStr = recipe.lutStrength / 100;
  const vig = recipe.effects.vignetteAmount * 0.01;
  const grain = recipe.effects.grainAmount * 0.0014;

  for (let py = 0; py < h; py++) {
    const ny = (py / Math.max(1, h - 1)) * 2 - 1;
    for (let px = 0; px < w; px++) {
      const idx = (py * w + px) * 4;
      const r0 = srgbToLinCh(src[idx] / 255);
      const g0 = srgbToLinCh(src[idx + 1] / 255);
      const b0 = srgbToLinCh(src[idx + 2] / 255);

      let lr = r0 * expGain * (wbR / wbNorm);
      let lg = g0 * expGain * (wbG / wbNorm);
      let lb = b0 * expGain * (wbB / wbNorm);

      // 与 WGSL global_tone 一致的动态影调与饱和度/自然饱和度顺序
      const y = Math.max(0.2126 * lr + 0.7152 * lg + 0.0722 * lb, 0);
      const l = y / (y + 0.18);
      const ev = con * (l - 0.5) * 2.0 + hi * l * l + sh * (1.0 - l) * (1.0 - l) + wh * l * l * l * l;
      const toneGain = Math.pow(2, ev);
      const blOff = bl * 0.04 * (1.0 - l);
      lr = Math.max(0, lr * toneGain + blOff);
      lg = Math.max(0, lg * toneGain + blOff);
      lb = Math.max(0, lb * toneGain + blOff);

      const ym0 = 0.2126 * lr + 0.7152 * lg + 0.0722 * lb;
      const mx = Math.max(lr, Math.max(lg, lb));
      const mn = Math.min(lr, Math.min(lg, lb));
      const sat = satBase * (1 + vibAmt * (1 - Math.max(0, Math.min(1, mx - mn))));
      lr = Math.max(0, ym0 + (lr - ym0) * sat);
      lg = Math.max(0, ym0 + (lg - ym0) * sat);
      lb = Math.max(0, ym0 + (lb - ym0) * sat);

      if (recipe.toneMapper === "agx") {
        [lr, lg, lb] = tonemapAgxRgb(lr, lg, lb);
      } else if (recipe.toneMapper === "sigmoid") {
        lr = tonemapSigmoidScalar(lr);
        lg = tonemapSigmoidScalar(lg);
        lb = tonemapSigmoidScalar(lb);
      } else if (recipe.toneMapper === "filmic") {
        lr = lr / (1 + lr);
        lg = lg / (1 + lg);
        lb = lb / (1 + lb);
      }

      let r = linToSrgbCh(lr);
      let g = linToSrgbCh(lg);
      let b = linToSrgbCh(lb);

      if (lutStr > 0.001 && recipe.lutId !== "none") {
        [r, g, b] = applyLutTint(r, g, b, recipe.lutId, lutStr);
      }

      if (forceMono) {
        const mono = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        r = mono;
        g = mono;
        b = mono;
      }

      if (Math.abs(vig) > 0.01) {
        const nx = (px / Math.max(1, w - 1)) * 2 - 1;
        const d2 = nx * nx + ny * ny;
        const vFactor = Math.max(0.25, 1 + vig * 0.45 * Math.max(0, d2 - 0.35));
        r = Math.max(0, Math.min(1, r * vFactor));
        g = Math.max(0, Math.min(1, g * vFactor));
        b = Math.max(0, Math.min(1, b * vFactor));
      }

      if (grain > 0.0001) {
        const hash = Math.sin(px * 12.9898 + py * 78.233) * 43758.5453;
        const n = (hash - Math.floor(hash) - 0.5) * grain;
        r = Math.max(0, Math.min(1, r + n));
        g = Math.max(0, Math.min(1, g + n));
        b = Math.max(0, Math.min(1, b + n));
      }

      dst[idx] = Math.round(r * 255);
      dst[idx + 1] = Math.round(g * 255);
      dst[idx + 2] = Math.round(b * 255);
      dst[idx + 3] = 255;
    }
  }
}

const resampledSourceCache = new WeakMap<
  HTMLCanvasElement,
  Map<number, { w: number; h: number; pixels: Uint8ClampedArray }>
>();

function getThumbnailSourcePixels(
  scene: GeneratedScene,
  targetLongEdge?: number,
): { w: number; h: number; pixels: Uint8ClampedArray } {
  const curLong = Math.max(scene.smallWidth, scene.smallHeight);
  if (!targetLongEdge || targetLongEdge <= curLong || !scene.canvas) {
    return { w: scene.smallWidth, h: scene.smallHeight, pixels: scene.smallPixels };
  }
  const srcLong = Math.max(scene.width, scene.height);
  const clampedLong = Math.min(srcLong, Math.round(targetLongEdge));
  if (clampedLong <= curLong) {
    return { w: scene.smallWidth, h: scene.smallHeight, pixels: scene.smallPixels };
  }
  let byEdge = resampledSourceCache.get(scene.canvas);
  if (!byEdge) {
    byEdge = new Map();
    resampledSourceCache.set(scene.canvas, byEdge);
  }
  const cached = byEdge.get(clampedLong);
  if (cached) return cached;

  const scale = clampedLong / Math.max(1, srcLong);
  const w = Math.max(1, Math.round(scene.width * scale));
  const h = Math.max(1, Math.round(scene.height * scale));
  const tmp = document.createElement("canvas");
  tmp.width = w;
  tmp.height = h;
  const tctx = tmp.getContext("2d", { willReadFrequently: true });
  if (!tctx) {
    return { w: scene.smallWidth, h: scene.smallHeight, pixels: scene.smallPixels };
  }
  tctx.imageSmoothingEnabled = true;
  tctx.imageSmoothingQuality = "high";
  tctx.drawImage(scene.canvas, 0, 0, w, h);
  const entry = { w, h, pixels: tctx.getImageData(0, 0, w, h).data };
  byEdge.set(clampedLong, entry);
  return entry;
}

/**
 * 利用 Offscreen Canvas 把当前活跃场景实时渲染成真正的风格缩略图，
 * Sigmoid / Filmic / AgX 与饱和度 -100 真灰轴与主 WGSL 严格对齐。
 */
export function renderRecipeThumbnail(
  scene: GeneratedScene,
  recipe: DevelopRecipe,
  targetLongEdge?: number,
): string {
  const { w, h, pixels: src } = getThumbnailSourcePixels(scene, targetLongEdge);
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  if (!ctx) return scene.dataUrl;

  const imgData = ctx.createImageData(w, h);
  developSrgbPixelBuffer(src, imgData.data, w, h, recipe);
  ctx.putImageData(imgData, 0, 0);
  return canvas.toDataURL("image/jpeg", targetLongEdge && targetLongEdge >= 320 ? 0.9 : 0.84);
}

/** 本地真实图像像素统计 → 深度逆向拆解白盒配方（当离线或浏览器预览时无损降级） */
export function reverseGradeFromPixels(
  pixels: Uint8ClampedArray,
  name: string,
): {
  recipe: DevelopRecipe;
  paletteHex: string[];
  summary: string;
} {
  const n = Math.max(1, pixels.length / 4);
  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let sumY = 0;
  let sumY2 = 0;
  let sumSat = 0;
  let darkCount = 0;
  let hiCount = 0;
  const lumBuckets: Array<[number, number, number, number]> = Array.from({ length: 5 }, () => [0, 0, 0, 0]);

  for (let i = 0; i < pixels.length; i += 4) {
    const r = pixels[i] / 255;
    const g = pixels[i + 1] / 255;
    const b = pixels[i + 2] / 255;
    const y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    const mx = Math.max(r, g, b);
    const mn = Math.min(r, g, b);
    const sat = mx > 0.001 ? (mx - mn) / mx : 0;

    sumR += r;
    sumG += g;
    sumB += b;
    sumY += y;
    sumY2 += y * y;
    sumSat += sat;
    if (y < 0.16) darkCount++;
    if (y > 0.82) hiCount++;

    const bi = Math.min(4, Math.floor(y * 5));
    lumBuckets[bi][0] += r;
    lumBuckets[bi][1] += g;
    lumBuckets[bi][2] += b;
    lumBuckets[bi][3] += 1;
  }

  const meanR = sumR / n;
  const meanG = sumG / n;
  const meanB = sumB / n;
  const meanY = sumY / n;
  const stdY = Math.sqrt(Math.max(0, sumY2 / n - meanY * meanY));
  const meanSat = sumSat / n;

  const exposureEv = Number(Math.max(-1.6, Math.min(1.6, (meanY - 0.44) * 2.6)).toFixed(2));
  const contrast = Math.round(Math.max(-45, Math.min(60, (stdY - 0.21) * 190)));
  const tempOffset = Math.round(Math.max(-65, Math.min(65, (meanR - meanB) * 155)));
  const tintOffset = Math.round(Math.max(-35, Math.min(35, ((meanR + meanB) * 0.5 - meanG) * 110)));
  const saturation = Math.round(Math.max(-100, Math.min(45, (meanSat - 0.34) * 145)));
  const vibrance = Math.round(Math.max(-30, Math.min(45, (meanSat - 0.26) * 95)));
  const highlights = Math.round(hiCount / n > 0.14 ? -38 : hiCount / n < 0.03 ? 14 : -18);
  const shadows = Math.round(darkCount / n > 0.25 ? -12 : 28);

  const isMono = meanSat < 0.055;
  const lutId: LutPresetId = isMono
    ? "leica-mono"
    : tempOffset > 14 && contrast > 12
      ? "kodak-2383"
      : tempOffset < -12
        ? "classic-chrome"
        : meanSat > 0.42
          ? "velvia-deep"
          : "alpine-dawn";

  const recipe = normalizeRecipe({
    ...cloneDefaultRecipe(),
    exposureEv,
    contrast,
    highlights,
    shadows,
    tempOffset,
    tintOffset,
    vibrance: isMono ? 0 : vibrance,
    saturation: isMono ? -100 : saturation,
    toneMapper: contrast > 20 ? "filmic" : "agx",
    lutId,
    lutStrength: isMono ? 85 : 46,
    detail: {
      ...cloneDefaultRecipe().detail,
      clarity: Math.round(contrast * 0.45),
      dehaze: Math.round(stdY > 0.24 ? 10 : -4),
    },
  });

  const toHex = (c: number) => Math.max(0, Math.min(255, Math.round(c * 255))).toString(16).padStart(2, "0");
  const paletteHex = lumBuckets
    .filter((b) => b[3] > 0)
    .map((b) => `#${toHex(b[0] / b[3])}${toHex(b[1] / b[3])}${toHex(b[2] / b[3])}`);

  return {
    recipe,
    paletteHex,
    summary: `已提取「${name}」色彩风格：曝光 ${exposureEv >= 0 ? "+" : ""}${exposureEv} EV · 对比度 ${contrast} · 色温 ${tempOffset >= 0 ? "+" : ""}${tempOffset} · 饱和度 ${isMono ? "黑白" : saturation}`,
  };
}

/** 计算实时软打样超色域统计与纸白光学模拟参数 */
export interface SoftProofAnalysis {
  space: SoftProofSpace;
  label: string;
  outOfGamutPct: number;
  peakChroma: number;
  cssFilter: string;
  paperTintOverlay: string | null;
}

export function analyzeSoftProofGamut(
  scene: GeneratedScene,
  recipe: DevelopRecipe,
  space: SoftProofSpace,
): SoftProofAnalysis {
  if (space === "off") {
    return {
      space,
      label: "关闭",
      outOfGamutPct: 0,
      peakChroma: 0,
      cssFilter: "none",
      paperTintOverlay: null,
    };
  }
  const px = scene.smallPixels;
  const total = Math.max(1, scene.smallWidth * scene.smallHeight);
  const satBoost = Math.max(0, 1 + recipe.saturation * 0.0085 + recipe.vibrance * 0.0045);
  const expBoost = Math.pow(2, recipe.exposureEv * 0.5);
  // 各目标色域的色度/高光边界阈值（相对标准 sRGB 工作空间）
  const chromaLimit =
    space === "fine-art-paper"
      ? 0.54
      : space === "srgb"
        ? 0.68
        : space === "adobe-rgb"
          ? 0.78
          : 0.84;
  const lumaFloor = space === "fine-art-paper" ? 0.055 : 0.015;
  const lumaCeil = space === "fine-art-paper" ? 0.93 : 0.985;

  let oog = 0;
  let peakChroma = 0;
  for (let i = 0; i < px.length; i += 4) {
    const r = Math.min(1.5, (px[i] / 255) * expBoost);
    const g = Math.min(1.5, (px[i + 1] / 255) * expBoost);
    const b = Math.min(1.5, (px[i + 2] / 255) * expBoost);
    const y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    const mx = Math.max(r, g, b);
    const mn = Math.min(r, g, b);
    const chroma = (mx - mn) * satBoost;
    if (chroma > peakChroma) peakChroma = chroma;
    if (chroma > chromaLimit || y > lumaCeil || (space === "fine-art-paper" && y < lumaFloor)) {
      oog++;
    }
  }

  const outOfGamutPct = Number(((oog / total) * 100).toFixed(1));

  if (space === "fine-art-paper") {
    return {
      space,
      label: "艺术微喷纸张",
      outOfGamutPct,
      peakChroma: Number(peakChroma.toFixed(2)),
      cssFilter: "contrast(0.91) brightness(1.03) saturate(0.88) sepia(0.06)",
      paperTintOverlay: "rgba(246, 241, 231, 0.06)",
    };
  }
  if (space === "srgb") {
    return {
      space,
      label: "sRGB（网页通用）",
      outOfGamutPct,
      peakChroma: Number(peakChroma.toFixed(2)),
      cssFilter: "saturate(0.96)",
      paperTintOverlay: null,
    };
  }
  if (space === "adobe-rgb") {
    return {
      space,
      label: "AdobeRGB（印刷）",
      outOfGamutPct,
      peakChroma: Number(peakChroma.toFixed(2)),
      cssFilter: "contrast(0.98) saturate(1.03)",
      paperTintOverlay: null,
    };
  }
  return {
    space,
    label: "Display P3（广色域屏）",
    outOfGamutPct,
    peakChroma: Number(peakChroma.toFixed(2)),
    cssFilter: "saturate(1.05)",
    paperTintOverlay: null,
  };
}

const thumbnailCache = new Map<string, string>();

/**
 * 带轻量 LRU 缓存的风格缩略图渲染（避免 InstantModePanel 在滑块拖动或高帧率交互时反复重算 CPU 像素）
 */
export function renderRecipeThumbnailCached(
  sceneKey: string,
  scene: GeneratedScene,
  recipe: DevelopRecipe,
  targetLongEdge?: number,
): string {
  const key = [
    sceneKey,
    scene.sceneRevision ?? scene.dataUrl.slice(-24),
    scene.width,
    scene.height,
    targetLongEdge ?? 0,
    recipe.exposureEv,
    recipe.contrast,
    recipe.highlights,
    recipe.shadows,
    recipe.whites,
    recipe.blacks,
    recipe.tempOffset,
    recipe.tintOffset,
    recipe.vibrance,
    recipe.saturation,
    recipe.toneMapper,
    recipe.lutId,
    recipe.lutStrength,
    recipe.detail.clarity,
    recipe.detail.dehaze,
    recipe.effects.vignetteAmount,
    recipe.effects.grainAmount,
  ].join("|");
  const hit = thumbnailCache.get(key);
  if (hit) return hit;
  const rendered = renderRecipeThumbnail(scene, recipe, targetLongEdge);
  if (thumbnailCache.size > 96) {
    const firstKey = thumbnailCache.keys().next().value;
    if (firstKey !== undefined) thumbnailCache.delete(firstKey);
  }
  thumbnailCache.set(key, rendered);
  return rendered;
}

// ── 设计 5：WAL v3 分支映射表守护（每资产每分支独立记录，绝不因演示态启动覆盖真实未保存编辑） ──
export const WAL_V3_STORAGE_KEY = "alba_session_wal_v3";
const WAL_V2_STORAGE_KEY = "alba_session_wal_v2";
const WAL_LEGACY_KEY = "alba_session_wal_v1";

export interface WalBranchEntry {
  assetId: string;
  filePath: string | null;
  photoFilename: string;
  branchId: string;
  parentId?: string | null;
  branchLabel: string;
  recipe: DevelopRecipe;
  opticalLab?: OpticalLabConfig;
  aiProgram?: AiProgramSpec;
  baselineOpticalLab?: OpticalLabConfig;
  baselineAiProgram?: AiProgramSpec;
  pins?: CanvasAiPin[];
  storyboardBaseline?: DevelopRecipe;
  storyboardSteps?: AiWhiteboxStep[];
  storyboardIndex?: number;
  compactTruncatedSteps?: boolean;
  dirtySeq: number;
  savedSeq: number;
  updatedAt: string;
}

export interface SessionWalStoreV3 {
  schema: "alba-wal/v3";
  lastActiveAssetId: string | null;
  lastActiveFilePath: string | null;
  lastActiveBranchId: string | null;
  entries: Record<string, WalBranchEntry>;
  updatedAt: string;
}

export interface SessionWalSnapshot {
  schema?: "alba-wal/v2";
  savedAt: string;
  activePhotoId: string;
  activeBranchId?: string;
  filePath?: string | null;
  photoFilename: string;
  branchLabel: string;
  dirtySeq: number;
  savedSeq: number;
  recipe: DevelopRecipe;
  opticalLab?: OpticalLabConfig;
  aiProgram?: AiProgramSpec;
}

export function normalizeAssetPathKey(filePath?: string | null): string | null {
  if (!filePath) return null;
  return filePath.replace(/\\/g, "/").replace(/\/+/g, "/").trim().toLowerCase();
}

function hasValidAssetId(assetId?: string | null): boolean {
  if (!assetId) return false;
  const trimmed = assetId.trim();
  return trimmed.length > 0 && trimmed !== "unknown";
}

export function makeWalEntryKey(
  assetId: string,
  filePath: string | null | undefined,
  branchId: string,
): string {
  if (hasValidAssetId(assetId)) {
    return `id:${assetId.trim()}::${branchId}`;
  }
  const normPath = normalizeAssetPathKey(filePath);
  return `path:${normPath || "unknown"}::${branchId}`;
}

function normalizeWalEntry(raw: Partial<WalBranchEntry>): WalBranchEntry | null {
  if (!raw || !raw.recipe || (!raw.assetId && !raw.filePath)) return null;
  const branchId = raw.branchId || "default";
  const storyboardSteps = Array.isArray(raw.storyboardSteps) ? raw.storyboardSteps : undefined;
  const compactTruncatedSteps = raw.compactTruncatedSteps === true ? true : undefined;
  const rawStoryboardIndex =
    typeof raw.storyboardIndex === "number" && Number.isFinite(raw.storyboardIndex)
      ? Math.round(raw.storyboardIndex)
      : undefined;
  const storyboardIndex = storyboardSteps
    ? rawStoryboardIndex !== undefined
      ? Math.max(0, Math.min(storyboardSteps.length, rawStoryboardIndex))
      : storyboardSteps.length
    : compactTruncatedSteps
      ? undefined
      : rawStoryboardIndex;
  return {
    assetId: hasValidAssetId(raw.assetId) ? raw.assetId!.trim() : "",
    filePath: raw.filePath ?? null,
    photoFilename: raw.photoFilename ?? "未命名",
    branchId,
    parentId: raw.parentId ?? null,
    branchLabel: raw.branchLabel ?? "原片直出",
    recipe: normalizeRecipe(raw.recipe),
    opticalLab: raw.opticalLab ? normalizeOpticalLab(raw.opticalLab) : undefined,
    aiProgram: raw.aiProgram,
    baselineOpticalLab: raw.baselineOpticalLab ? normalizeOpticalLab(raw.baselineOpticalLab) : undefined,
    baselineAiProgram: raw.baselineAiProgram,
    pins: Array.isArray(raw.pins) ? raw.pins : undefined,
    storyboardBaseline: raw.storyboardBaseline ? normalizeRecipe(raw.storyboardBaseline) : undefined,
    storyboardSteps,
    storyboardIndex,
    compactTruncatedSteps,
    dirtySeq: typeof raw.dirtySeq === "number" ? raw.dirtySeq : 1,
    savedSeq: typeof raw.savedSeq === "number" ? raw.savedSeq : 0,
    updatedAt: raw.updatedAt ?? "",
  };
}

export function readSessionWalV3(): SessionWalStoreV3 | null {
  try {
    const rawV3 = localStorage.getItem(WAL_V3_STORAGE_KEY);
    if (rawV3) {
      const parsed = JSON.parse(rawV3) as Partial<SessionWalStoreV3>;
      if (parsed && parsed.entries && typeof parsed.entries === "object") {
        const cleanEntries: Record<string, WalBranchEntry> = {};
        for (const [k, v] of Object.entries(parsed.entries)) {
          const norm = normalizeWalEntry(v);
          if (norm) cleanEntries[k] = norm;
        }
        return {
          schema: "alba-wal/v3",
          lastActiveAssetId: parsed.lastActiveAssetId ?? null,
          lastActiveFilePath: parsed.lastActiveFilePath ?? null,
          lastActiveBranchId: parsed.lastActiveBranchId ?? null,
          entries: cleanEntries,
          updatedAt: parsed.updatedAt ?? "",
        };
      }
    }

    // 优雅迁移 v2 / v1 旧格式到 v3 分支映射表（不丢失真实路径与未保存修订号）
    const legacyRaw = localStorage.getItem(WAL_V2_STORAGE_KEY) ?? localStorage.getItem(WAL_LEGACY_KEY);
    if (!legacyRaw) return null;
    const legacy = JSON.parse(legacyRaw) as Partial<SessionWalSnapshot>;
    if (!legacy || !legacy.recipe || !legacy.activePhotoId) return null;
    const branchId = legacy.activeBranchId || "default";
    const entry = normalizeWalEntry({
      assetId: legacy.activePhotoId,
      filePath: legacy.filePath ?? null,
      photoFilename: legacy.photoFilename ?? "未命名",
      branchId,
      branchLabel: legacy.branchLabel ?? "原片直出",
      recipe: legacy.recipe,
      opticalLab: legacy.opticalLab,
      aiProgram: legacy.aiProgram,
      dirtySeq: typeof legacy.dirtySeq === "number" ? legacy.dirtySeq : 1,
      savedSeq: typeof legacy.savedSeq === "number" ? legacy.savedSeq : 0,
      updatedAt: legacy.savedAt ?? "",
    });
    if (!entry) return null;
    const key = makeWalEntryKey(entry.assetId, entry.filePath, entry.branchId);
    const migrated: SessionWalStoreV3 = {
      schema: "alba-wal/v3",
      lastActiveAssetId: entry.assetId,
      lastActiveFilePath: entry.filePath,
      lastActiveBranchId: entry.branchId,
      entries: { [key]: entry },
      updatedAt: entry.updatedAt,
    };
    return migrated;
  } catch {
    return null;
  }
}

function isSameWalBranch(
  entry: Partial<WalBranchEntry>,
  assetId: string,
  filePath: string | null | undefined,
  branchId: string,
): boolean {
  if ((entry.branchId || "default") !== branchId) return false;
  const targetHasId = hasValidAssetId(assetId);
  const entryHasId = hasValidAssetId(entry.assetId);
  if (targetHasId && entryHasId) {
    return entry.assetId!.trim() === assetId.trim();
  }
  const normPath = normalizeAssetPathKey(filePath);
  if (!entryHasId && normPath) {
    return normalizeAssetPathKey(entry.filePath) === normPath;
  }
  return false;
}

function removeLegacyWalKeys(): void {
  try {
    localStorage.removeItem(WAL_V2_STORAGE_KEY);
    localStorage.removeItem(WAL_LEGACY_KEY);
  } catch {
    // 忽略
  }
}

function toCompactTailStep(step: AiWhiteboxStep): AiWhiteboxStep {
  const { baseSnapshot: _baseSnapshot, snapshot: _snapshot, ...rest } = step;
  return { ...rest };
}

function compactWalEntry(
  entry: WalBranchEntry,
  options: { dropPins: boolean; keepTailStep: boolean },
): WalBranchEntry {
  const steps = entry.storyboardSteps;
  const hadSteps = Boolean(steps && steps.length > 0);
  let compactSteps: AiWhiteboxStep[] | undefined;
  let compactIndex: number | undefined;
  let compactTruncated: true | undefined;

  if (hadSteps && steps) {
    if (options.keepTailStep) {
      const activeIdx =
        typeof entry.storyboardIndex === "number" && Number.isFinite(entry.storyboardIndex)
          ? Math.max(0, Math.min(steps.length, Math.round(entry.storyboardIndex)))
          : steps.length;
      const tailStep = steps[Math.max(0, activeIdx - 1)];
      compactSteps = tailStep ? [toCompactTailStep(tailStep)] : undefined;
      compactIndex = compactSteps ? compactSteps.length : undefined;
    }
    compactTruncated = true;
  } else if (steps) {
    compactSteps = [];
    compactIndex = 0;
  } else if (entry.compactTruncatedSteps === true) {
    compactTruncated = true;
  }

  return {
    assetId: entry.assetId,
    filePath: entry.filePath,
    photoFilename: entry.photoFilename,
    branchId: entry.branchId,
    parentId: entry.parentId,
    branchLabel: entry.branchLabel,
    recipe: entry.recipe,
    opticalLab: entry.opticalLab,
    aiProgram: entry.aiProgram,
    pins: !options.dropPins && entry.pins && entry.pins.length > 0 ? entry.pins : undefined,
    storyboardSteps: compactSteps,
    storyboardIndex: compactIndex,
    compactTruncatedSteps: compactTruncated,
    dirtySeq: entry.dirtySeq,
    savedSeq: entry.savedSeq,
    updatedAt: entry.updatedAt,
  };
}

export function writeSessionWalV3(store: SessionWalStoreV3): boolean {
  try {
    localStorage.setItem(WAL_V3_STORAGE_KEY, JSON.stringify({ ...store, schema: "alba-wal/v3" }));
    return true;
  } catch {
    return false;
  }
}

/**
 * R6-01：真实磁盘侧车保存成功后，从 localStorage WAL 映射表中移除已被覆盖（dirtySeq <= maxSavedSeq）的同分支旧条目。
 * 直接基于原始 JSON 删除条目（不触发其他分支的 normalizeRecipe 膨胀），在满配额下体积严格缩小从而 100% 写入成功，
 * 同时完整保留其他分支尚未保存的脏条目；极端异常下逐条淘汰干净条目或移除 WAL 键，绝不让已保存旧脏记录复活。
 */
export function clearSavedSessionWalEntry(
  assetId: string,
  filePath: string | null | undefined,
  branchId: string,
  maxSavedSeq: number,
  options?: { updateLastActive?: boolean; updatedAt?: string },
): boolean {
  try {
    const rawV3 = localStorage.getItem(WAL_V3_STORAGE_KEY);
    if (!rawV3) {
      const legacy = readSessionWalV3();
      if (
        legacy &&
        Object.values(legacy.entries).some(
          (e) => isSameWalBranch(e, assetId, filePath, branchId) && e.dirtySeq <= maxSavedSeq,
        )
      ) {
        removeLegacyWalKeys();
      }
      return true;
    }

    const parsed = JSON.parse(rawV3) as Partial<SessionWalStoreV3>;
    if (!parsed || !parsed.entries || typeof parsed.entries !== "object") {
      localStorage.removeItem(WAL_V3_STORAGE_KEY);
      removeLegacyWalKeys();
      return true;
    }

    const nextEntries: Record<string, Partial<WalBranchEntry>> = { ...parsed.entries };
    let removedAny = false;
    for (const [k, v] of Object.entries(nextEntries)) {
      const dirtySeq = typeof v?.dirtySeq === "number" ? v.dirtySeq : 1;
      if (v && isSameWalBranch(v, assetId, filePath, branchId) && dirtySeq <= maxSavedSeq) {
        delete nextEntries[k];
        removedAny = true;
      }
    }

    const shouldUpdateActive = options?.updateLastActive !== false;
    const withUpdatedActive = {
      ...parsed,
      schema: "alba-wal/v3" as const,
      lastActiveAssetId: shouldUpdateActive
        ? hasValidAssetId(assetId)
          ? assetId.trim()
          : (parsed.lastActiveAssetId ?? null)
        : (parsed.lastActiveAssetId ?? null),
      lastActiveFilePath: shouldUpdateActive
        ? (filePath ?? parsed.lastActiveFilePath ?? null)
        : (parsed.lastActiveFilePath ?? null),
      lastActiveBranchId: shouldUpdateActive ? branchId : (parsed.lastActiveBranchId ?? null),
      entries: nextEntries,
      updatedAt: options?.updatedAt ?? parsed.updatedAt ?? "",
    };

    if (!removedAny) {
      if (shouldUpdateActive) {
        try {
          localStorage.setItem(WAL_V3_STORAGE_KEY, JSON.stringify(withUpdatedActive));
        } catch {
          // 没有任何需要删除的旧脏条目，满配额下保持原样即可
        }
      }
      return true;
    }

    // 1) 优先更新 lastActive 指针并写回（绝大多数情况体积严格小于 rawV3）
    try {
      localStorage.setItem(WAL_V3_STORAGE_KEY, JSON.stringify(withUpdatedActive));
      removeLegacyWalKeys();
      return true;
    } catch {
      // 继续回退
    }

    // 2) 保持原 lastActive 与 updatedAt 不变（仅删掉目标键，严格短于 rawV3）
    const preserveMeta = { ...parsed, entries: nextEntries };
    try {
      localStorage.setItem(WAL_V3_STORAGE_KEY, JSON.stringify(preserveMeta));
      removeLegacyWalKeys();
      return true;
    } catch {
      // 继续回退
    }

    // 3) 极端异常下逐条淘汰其他已保存干净条目，绝不牺牲其他分支未保存脏条目
    const cleanKeys = Object.keys(nextEntries)
      .filter((k) => {
        const e = nextEntries[k];
        const d = typeof e?.dirtySeq === "number" ? e.dirtySeq : 1;
        const s = typeof e?.savedSeq === "number" ? e.savedSeq : 0;
        return d <= s;
      })
      .sort((a, b) => (nextEntries[a]?.updatedAt || "").localeCompare(nextEntries[b]?.updatedAt || ""));
    while (cleanKeys.length > 0) {
      const drop = cleanKeys.shift();
      if (drop) delete nextEntries[drop];
      try {
        localStorage.setItem(WAL_V3_STORAGE_KEY, JSON.stringify({ ...preserveMeta, entries: nextEntries }));
        removeLegacyWalKeys();
        return true;
      } catch {
        // 继续淘汰
      }
    }

    // 4) 最后兜底：若已空或仍无法写回，直接移除整个 WAL 键，绝不留下被覆盖的旧脏条目
    const hadRemainingDirty = Object.values(nextEntries).some((e) => {
      const d = typeof e?.dirtySeq === "number" ? e.dirtySeq : 1;
      const s = typeof e?.savedSeq === "number" ? e.savedSeq : 0;
      return d > s;
    });
    localStorage.removeItem(WAL_V3_STORAGE_KEY);
    removeLegacyWalKeys();
    return !hadRemainingDirty;
  } catch {
    return false;
  }
}

export interface UpsertSessionWalOptions {
  updateLastActive?: boolean;
  pruneCleanOnQuota?: boolean;
  allowCompactFallback?: boolean;
  invalidateStaleMaxSavedSeq?: number;
}

/**
 * 增量写入单个分支 WAL 条目（永不删除或覆写其他真实资产/分支的未装载未保存条目！）
 */
export function upsertSessionWalEntry(
  entry: WalBranchEntry,
  options?: UpsertSessionWalOptions,
): boolean {
  try {
    const existing = readSessionWalV3() ?? {
      schema: "alba-wal/v3" as const,
      lastActiveAssetId: null,
      lastActiveFilePath: null,
      lastActiveBranchId: null,
      entries: {},
      updatedAt: entry.updatedAt,
    };
    const key = makeWalEntryKey(entry.assetId, entry.filePath, entry.branchId);
    let prevKey = key;
    let prevEntry = existing.entries[key];
    // 兼容旧版以路径为键的同 assetId 条目，写回时平滑迁移到 id: 键（绝不触碰不同 assetId 的同路径条目）
    if (!prevEntry && hasValidAssetId(entry.assetId)) {
      for (const [k, v] of Object.entries(existing.entries)) {
        if (hasValidAssetId(v.assetId) && v.assetId.trim() === entry.assetId.trim() && v.branchId === entry.branchId) {
          prevKey = k;
          prevEntry = v;
          break;
        }
      }
    }
    // 保护规则：若已有同资产同分支条目存在未保存修改（dirtySeq > savedSeq），绝不允许用低修订号覆写
    if (
      prevEntry &&
      prevEntry.dirtySeq > prevEntry.savedSeq &&
      entry.dirtySeq < prevEntry.dirtySeq
    ) {
      return true;
    }

    const nextEntries: Record<string, WalBranchEntry> = {
      ...existing.entries,
    };
    if (prevKey !== key) {
      delete nextEntries[prevKey];
    }
    const normalizedEntry: WalBranchEntry = {
      ...entry,
      assetId: hasValidAssetId(entry.assetId) ? entry.assetId.trim() : "",
      recipe: normalizeRecipe(entry.recipe),
      opticalLab: entry.opticalLab ? normalizeOpticalLab(entry.opticalLab) : undefined,
      baselineOpticalLab: entry.baselineOpticalLab
        ? normalizeOpticalLab(entry.baselineOpticalLab)
        : undefined,
      storyboardIndex: Array.isArray(entry.storyboardSteps)
        ? typeof entry.storyboardIndex === "number" && Number.isFinite(entry.storyboardIndex)
          ? Math.max(0, Math.min(entry.storyboardSteps.length, Math.round(entry.storyboardIndex)))
          : entry.storyboardSteps.length
        : entry.compactTruncatedSteps
          ? undefined
          : entry.storyboardIndex,
    };
    nextEntries[key] = normalizedEntry;
    // 超过 48 条时仅淘汰最旧的已保存条目，绝不淘汰未保存真实路径条目
    const keys = Object.keys(nextEntries);
    if (keys.length > 48) {
      const cleanOldest = keys
        .filter((k) => k !== key && nextEntries[k].dirtySeq <= nextEntries[k].savedSeq)
        .sort((a, b) => (nextEntries[a].updatedAt || "").localeCompare(nextEntries[b].updatedAt || ""));
      while (Object.keys(nextEntries).length > 48 && cleanOldest.length > 0) {
        const drop = cleanOldest.shift();
        if (drop) delete nextEntries[drop];
      }
    }

    const shouldUpdateActive = options?.updateLastActive !== false;
    const buildStore = (entries: Record<string, WalBranchEntry>, updateActive: boolean): SessionWalStoreV3 => ({
      schema: "alba-wal/v3",
      lastActiveAssetId: updateActive ? normalizedEntry.assetId : existing.lastActiveAssetId,
      lastActiveFilePath: updateActive ? normalizedEntry.filePath : existing.lastActiveFilePath,
      lastActiveBranchId: updateActive ? normalizedEntry.branchId : existing.lastActiveBranchId,
      entries,
      updatedAt: normalizedEntry.updatedAt,
    });

    if (writeSessionWalV3(buildStore(nextEntries, shouldUpdateActive))) {
      removeLegacyWalKeys();
      return true;
    }

    // R6-01：已保存干净条目（savedSeq >= dirtySeq）写入受配额限制时，直接删除该分支已保存旧条目
    if (normalizedEntry.dirtySeq <= normalizedEntry.savedSeq) {
      return clearSavedSessionWalEntry(
        normalizedEntry.assetId,
        normalizedEntry.filePath,
        normalizedEntry.branchId,
        normalizedEntry.savedSeq,
        { updateLastActive: shouldUpdateActive, updatedAt: normalizedEntry.updatedAt },
      );
    }

    // 脏条目超配额时的逐级回退（仅在调用方允许时执行，避免静默吞掉普通编辑的 WAL 不可用告警）
    if (options?.pruneCleanOnQuota) {
      const cleanOldest = Object.keys(nextEntries)
        .filter((k) => k !== key && nextEntries[k].dirtySeq <= nextEntries[k].savedSeq)
        .sort((a, b) => (nextEntries[a].updatedAt || "").localeCompare(nextEntries[b].updatedAt || ""));
      while (cleanOldest.length > 0) {
        const drop = cleanOldest.shift();
        if (drop) delete nextEntries[drop];
        if (writeSessionWalV3(buildStore(nextEntries, shouldUpdateActive))) {
          removeLegacyWalKeys();
          return true;
        }
      }
    }

    if (options?.allowCompactFallback) {
      const hasSteps = Boolean(normalizedEntry.storyboardSteps && normalizedEntry.storyboardSteps.length > 0);
      const hasPins = Boolean(normalizedEntry.pins && normalizedEntry.pins.length > 0);
      const compactCandidates: Array<{ dropPins: boolean; keepTailStep: boolean }> = [];
      if (hasSteps) {
        compactCandidates.push({ dropPins: false, keepTailStep: true });
      }
      compactCandidates.push({ dropPins: false, keepTailStep: false });
      if (hasPins) {
        if (hasSteps) {
          compactCandidates.push({ dropPins: true, keepTailStep: true });
        }
        compactCandidates.push({ dropPins: true, keepTailStep: false });
      }
      for (const candidate of compactCandidates) {
        nextEntries[key] = compactWalEntry(normalizedEntry, candidate);
        if (
          writeSessionWalV3(buildStore(nextEntries, shouldUpdateActive)) ||
          (shouldUpdateActive && writeSessionWalV3(buildStore(nextEntries, false)))
        ) {
          removeLegacyWalKeys();
          return true;
        }
      }
    }

    // 若仍超限且本次写入已知最新已保存序号，务必清除已被保存覆盖的旧脏条目，避免重载复活旧值覆盖磁盘
    if (typeof options?.invalidateStaleMaxSavedSeq === "number" && options.invalidateStaleMaxSavedSeq >= 0) {
      clearSavedSessionWalEntry(
        normalizedEntry.assetId,
        normalizedEntry.filePath,
        normalizedEntry.branchId,
        options.invalidateStaleMaxSavedSeq,
        { updateLastActive: false },
      );
    }

    return false;
  } catch {
    return false;
  }
}

export function findMatchingWalEntries(
  store: SessionWalStoreV3 | null,
  assetId: string,
  filePath?: string | null,
): WalBranchEntry[] {
  if (!store) return [];
  const targetHasId = hasValidAssetId(assetId);
  const normTargetId = targetHasId ? assetId.trim() : "";
  const normPath = normalizeAssetPathKey(filePath);
  return Object.values(store.entries).filter((entry) => {
    const entryHasId = hasValidAssetId(entry.assetId);
    // 有不可变 assetId 时只按 assetId 精确匹配；同路径不同 assetId 的新 RAW 绝不继承旧片 WAL！
    if (targetHasId && entryHasId) {
      return entry.assetId.trim() === normTargetId;
    }
    // 仅当历史 WAL 条目完全没有 assetId 时才允许按路径回退
    if (!entryHasId && normPath) {
      return normalizeAssetPathKey(entry.filePath) === normPath;
    }
    return false;
  });
}

export function writeSessionWal(snap: SessionWalSnapshot): boolean {
  return upsertSessionWalEntry({
    assetId: snap.activePhotoId,
    filePath: snap.filePath ?? null,
    photoFilename: snap.photoFilename,
    branchId: snap.activeBranchId || "default",
    branchLabel: snap.branchLabel,
    recipe: snap.recipe,
    opticalLab: snap.opticalLab,
    aiProgram: snap.aiProgram,
    dirtySeq: snap.dirtySeq,
    savedSeq: snap.savedSeq,
    updatedAt: snap.savedAt,
  });
}

export function readSessionWal(): SessionWalSnapshot | null {
  const store = readSessionWalV3();
  if (!store) return null;
  const entries = Object.values(store.entries);
  if (entries.length === 0) return null;
  const target =
    entries.find(
      (e) =>
        (store.lastActiveFilePath &&
          normalizeAssetPathKey(e.filePath) === normalizeAssetPathKey(store.lastActiveFilePath) &&
          (!store.lastActiveBranchId || e.branchId === store.lastActiveBranchId)) ||
        (store.lastActiveAssetId &&
          e.assetId === store.lastActiveAssetId &&
          (!store.lastActiveBranchId || e.branchId === store.lastActiveBranchId)),
    ) ?? entries[0];
  return {
    schema: "alba-wal/v2",
    savedAt: target.updatedAt,
    activePhotoId: target.assetId,
    activeBranchId: target.branchId,
    filePath: target.filePath,
    photoFilename: target.photoFilename,
    branchLabel: target.branchLabel,
    dirtySeq: target.dirtySeq,
    savedSeq: target.savedSeq,
    recipe: target.recipe,
    opticalLab: target.opticalLab,
    aiProgram: target.aiProgram,
  };
}

export function clearSessionWal(): void {
  try {
    localStorage.removeItem(WAL_V3_STORAGE_KEY);
    localStorage.removeItem(WAL_V2_STORAGE_KEY);
    localStorage.removeItem(WAL_LEGACY_KEY);
  } catch {
    // 忽略
  }
}
