//! Alba 动态修图故事线引擎、规范 `.alba-flow.json` v2 序列化、个人美学品味雷达与日志脱敏工具。

import { evaluateMonotoneSpline, isToneCurveIdentity } from "./toneCurveMath";
import {
  cloneDefaultRecipe,
  DEFAULT_OPTICAL_LAB,
  hasActiveOpticalLab,
  HSL_COLOR_ORDER,
  normalizeOpticalLab,
  normalizeRecipe,
  type AiProgramSpec,
  type AiWhiteboxStep,
  type CanvasAiPin,
  type CurvePoint,
  type DevelopRecipe,
  type LocalMaskLayer,
  type LutPresetId,
  type OpticalLabConfig,
  type PhotoAsset,
  type PhotoFlag,
  type ToneMapperMode,
} from "../types/alba";
import type { LookVariant } from "./recipePreviewRenderer";

export function deepCloneRecipe(r: DevelopRecipe): DevelopRecipe {
  return normalizeRecipe({
    ...r,
    toneCurve: {
      rgb: r.toneCurve.rgb.map((p) => ({ ...p })),
      red: r.toneCurve.red.map((p) => ({ ...p })),
      green: r.toneCurve.green.map((p) => ({ ...p })),
      blue: r.toneCurve.blue.map((p) => ({ ...p })),
    },
    hsl: {
      red: { ...r.hsl.red },
      orange: { ...r.hsl.orange },
      yellow: { ...r.hsl.yellow },
      green: { ...r.hsl.green },
      aqua: { ...r.hsl.aqua },
      blue: { ...r.hsl.blue },
      purple: { ...r.hsl.purple },
      magenta: { ...r.hsl.magenta },
    },
    colorGrading: {
      shadows: { ...r.colorGrading.shadows },
      midtones: { ...r.colorGrading.midtones },
      highlights: { ...r.colorGrading.highlights },
      global: { ...r.colorGrading.global },
      balance: r.colorGrading.balance,
      blending: r.colorGrading.blending,
    },
    detail: { ...r.detail },
    effects: { ...r.effects },
    geometry: {
      ...r.geometry,
      crop: { ...r.geometry.crop },
    },
    masks: r.masks.map((m) => ({ ...m, adjustments: { ...m.adjustments } })),
    spots: r.spots.map((s) => ({ ...s })),
  });
}

/** 完整检测配方相对默认中性值是否有任意维度修改（包含曲线/HSL/色轮/细节/效果/裁切/蒙版/污点） */
export function isRecipeModified(r: DevelopRecipe): boolean {
  if (
    Math.abs(r.exposureEv) > 0.005 ||
    r.contrast !== 0 ||
    r.highlights !== 0 ||
    r.shadows !== 0 ||
    r.whites !== 0 ||
    r.blacks !== 0 ||
    r.tempOffset !== 0 ||
    r.tintOffset !== 0 ||
    r.vibrance !== 0 ||
    r.saturation !== 0 ||
    r.toneMapper !== "agx" ||
    (r.lutId !== "none" && r.lutStrength > 0)
  ) {
    return true;
  }
  if (!isToneCurveIdentity(r.toneCurve)) return true;
  if (
    HSL_COLOR_ORDER.some((c) => {
      const ch = r.hsl[c];
      return ch.hue !== 0 || ch.sat !== 0 || ch.lum !== 0;
    })
  ) {
    return true;
  }
  const cg = r.colorGrading;
  if (
    cg.shadows.sat > 0 ||
    cg.shadows.lum !== 0 ||
    cg.midtones.sat > 0 ||
    cg.midtones.lum !== 0 ||
    cg.highlights.sat > 0 ||
    cg.highlights.lum !== 0 ||
    cg.global.sat > 0 ||
    cg.global.lum !== 0 ||
    cg.balance !== 0
  ) {
    return true;
  }
  const d = r.detail;
  if (
    d.clarity !== 0 ||
    d.texture !== 0 ||
    d.dehaze !== 0 ||
    d.sharpening > 0 ||
    d.denoiseLuma > 0 ||
    d.denoiseColor > 0
  ) {
    return true;
  }
  const e = r.effects;
  if (e.vignetteAmount !== 0 || e.grainAmount > 0) return true;
  const g = r.geometry;
  if (
    g.crop.x > 0.001 ||
    g.crop.y > 0.001 ||
    g.crop.w < 0.999 ||
    g.crop.h < 0.999 ||
    Math.abs(g.straightenDeg) > 0.05 ||
    Math.abs(g.perspectiveV) > 0.5 ||
    Math.abs(g.perspectiveH) > 0.5 ||
    g.flipH ||
    g.flipV
  ) {
    return true;
  }
  if (r.masks.length > 0 || r.spots.length > 0) return true;
  return false;
}

/** 检测分支全量状态（配方 + 光学实验室 + AiProgram + 落针）是否相对中性默认存在任意修改 */
export function isBranchStateModified(state: {
  recipe: DevelopRecipe;
  opticalLab?: OpticalLabConfig | null;
  aiProgram?: AiProgramSpec | null;
  pins?: CanvasAiPin[] | null;
}): boolean {
  if (isRecipeModified(state.recipe)) return true;
  if (hasActiveOpticalLab(state.opticalLab)) return true;
  if (state.aiProgram && Object.keys(state.aiProgram).length > 0) return true;
  if (Array.isArray(state.pins) && state.pins.length > 0) return true;
  return false;
}

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

function lerpCurvePoints(basePts: CurvePoint[], targetPts: CurvePoint[], k: number): CurvePoint[] {
  if (Math.abs(k - 1) < 1e-4) return targetPts.map((p) => ({ ...p }));
  if (k <= 0.001) return basePts.map((p) => ({ ...p }));
  // 以真实前态曲线采样为基线（绝不误用默认对角线 y=x），合并双方 X 节点后线性插值
  const xSet = new Map<number, number>();
  for (const pt of targetPts) xSet.set(Math.round(pt.x * 10000), pt.x);
  for (const pt of basePts) {
    const key = Math.round(pt.x * 10000);
    if (!xSet.has(key)) xSet.set(key, pt.x);
  }
  const xs = Array.from(xSet.values()).sort((a, b) => a - b);
  return xs.map((x) => {
    const baseY = evaluateMonotoneSpline(basePts, x);
    const targetY = evaluateMonotoneSpline(targetPts, x);
    return {
      x,
      y: Number(clamp(baseY + (targetY - baseY) * k, 0, 1).toFixed(4)),
    };
  });
}

/**
 * 局部蒙版按强度 k 线性缩放：
 * 严禁同时乘 opacity 与 adjustments（否则产生 k² 二次方衰减）！
 * 新增蒙版保留原 opacity，仅按 k 缩放局部调整增量；修改蒙版按前态真实差值插值。
 */
function scaleMaskLayer(mask: LocalMaskLayer, k: number, prevMask?: LocalMaskLayer): LocalMaskLayer {
  const adj = mask.adjustments;
  if (prevMask) {
    const pa = prevMask.adjustments;
    const nextOpacity =
      prevMask.opacity !== mask.opacity
        ? Math.round(clamp(prevMask.opacity + (mask.opacity - prevMask.opacity) * Math.min(1, k), 0, 100))
        : mask.opacity;
    return {
      ...mask,
      opacity: nextOpacity,
      adjustments: {
        exposureEv: Number(clamp(pa.exposureEv + (adj.exposureEv - pa.exposureEv) * k, -4, 4).toFixed(2)),
        contrast: Math.round(clamp(pa.contrast + (adj.contrast - pa.contrast) * k, -100, 100)),
        highlights: Math.round(clamp(pa.highlights + (adj.highlights - pa.highlights) * k, -100, 100)),
        shadows: Math.round(clamp(pa.shadows + (adj.shadows - pa.shadows) * k, -100, 100)),
        tempOffset: Math.round(clamp(pa.tempOffset + (adj.tempOffset - pa.tempOffset) * k, -100, 100)),
        tintOffset: Math.round(clamp(pa.tintOffset + (adj.tintOffset - pa.tintOffset) * k, -100, 100)),
        saturation: Math.round(clamp(pa.saturation + (adj.saturation - pa.saturation) * k, -100, 100)),
        clarity: Math.round(clamp(pa.clarity + (adj.clarity - pa.clarity) * k, -100, 100)),
      },
    };
  }
  return {
    ...mask,
    opacity: mask.opacity,
    adjustments: {
      exposureEv: Number(clamp(adj.exposureEv * k, -4, 4).toFixed(2)),
      contrast: Math.round(clamp(adj.contrast * k, -100, 100)),
      highlights: Math.round(clamp(adj.highlights * k, -100, 100)),
      shadows: Math.round(clamp(adj.shadows * k, -100, 100)),
      tempOffset: Math.round(clamp(adj.tempOffset * k, -100, 100)),
      tintOffset: Math.round(clamp(adj.tintOffset * k, -100, 100)),
      saturation: Math.round(clamp(adj.saturation * k, -100, 100)),
      clarity: Math.round(clamp(adj.clarity * k, -100, 100)),
    },
  };
}

/** 比较 before -> after 生成人类可读的真实修图步骤摘要与差值 */
export function buildDiffStoryboardStep(
  before: DevelopRecipe,
  after: DevelopRecipe,
  meta: {
    id?: string;
    label?: string;
    reason?: string;
    author: "human" | "ai" | "mobile" | "preset";
    modelName?: string;
    toolName?: string;
    timestamp?: string;
    opticalLabSnapshot?: OpticalLabConfig;
    aiProgramSnapshot?: AiProgramSpec;
  },
): AiWhiteboxStep | null {
  const changes: string[] = [];
  const delta: Partial<DevelopRecipe> = {};

  const numDiff = (a: number, b: number, eps = 0.005) => Math.abs(b - a) > eps;

  if (numDiff(before.exposureEv, after.exposureEv, 0.01)) {
    const d = Number((after.exposureEv - before.exposureEv).toFixed(2));
    delta.exposureEv = d;
    changes.push(`曝光 ${d >= 0 ? "+" : ""}${d} EV`);
  }
  if (numDiff(before.contrast, after.contrast, 0.5)) {
    delta.contrast = Math.round(after.contrast - before.contrast);
    changes.push(`对比度 ${delta.contrast >= 0 ? "+" : ""}${delta.contrast}`);
  }
  if (numDiff(before.highlights, after.highlights, 0.5)) {
    delta.highlights = Math.round(after.highlights - before.highlights);
    changes.push(`高光 ${delta.highlights >= 0 ? "+" : ""}${delta.highlights}`);
  }
  if (numDiff(before.shadows, after.shadows, 0.5)) {
    delta.shadows = Math.round(after.shadows - before.shadows);
    changes.push(`阴影 ${delta.shadows >= 0 ? "+" : ""}${delta.shadows}`);
  }
  if (numDiff(before.whites, after.whites, 0.5)) {
    delta.whites = Math.round(after.whites - before.whites);
    changes.push(`白色 ${delta.whites >= 0 ? "+" : ""}${delta.whites}`);
  }
  if (numDiff(before.blacks, after.blacks, 0.5)) {
    delta.blacks = Math.round(after.blacks - before.blacks);
    changes.push(`黑色 ${delta.blacks >= 0 ? "+" : ""}${delta.blacks}`);
  }
  if (numDiff(before.tempOffset, after.tempOffset, 0.5)) {
    delta.tempOffset = Math.round(after.tempOffset - before.tempOffset);
    changes.push(`色温 ${delta.tempOffset >= 0 ? "+" : ""}${delta.tempOffset}`);
  }
  if (numDiff(before.tintOffset, after.tintOffset, 0.5)) {
    delta.tintOffset = Math.round(after.tintOffset - before.tintOffset);
    changes.push(`色调 ${delta.tintOffset >= 0 ? "+" : ""}${delta.tintOffset}`);
  }
  if (numDiff(before.vibrance, after.vibrance, 0.5)) {
    delta.vibrance = Math.round(after.vibrance - before.vibrance);
    changes.push(`自然饱和 ${delta.vibrance >= 0 ? "+" : ""}${delta.vibrance}`);
  }
  if (numDiff(before.saturation, after.saturation, 0.5)) {
    delta.saturation = Math.round(after.saturation - before.saturation);
    changes.push(`饱和 ${delta.saturation >= 0 ? "+" : ""}${delta.saturation}`);
  }
  if (before.toneMapper !== after.toneMapper) {
    delta.toneMapper = after.toneMapper;
    const tmLabel =
      after.toneMapper === "agx"
        ? "自然高光（柔和）"
        : after.toneMapper === "sigmoid"
          ? "胶片反差（均衡）"
          : after.toneMapper === "filmic"
            ? "电影质感（浓郁）"
            : "原片直出（中性）";
    changes.push(`色调映射 ${tmLabel}`);
  }
  if (before.lutId !== after.lutId || Math.abs(before.lutStrength - after.lutStrength) >= 1) {
    delta.lutId = after.lutId;
    delta.lutStrength = after.lutStrength;
    changes.push(after.lutId === "none" ? "关闭色彩滤镜" : `风格滤镜 ${after.lutStrength}%`);
  }
  if (JSON.stringify(before.toneCurve) !== JSON.stringify(after.toneCurve)) {
    delta.toneCurve = after.toneCurve;
    changes.push("色调曲线");
  }
  if (JSON.stringify(before.hsl) !== JSON.stringify(after.hsl)) {
    delta.hsl = after.hsl;
    changes.push("分色调整");
  }
  if (JSON.stringify(before.colorGrading) !== JSON.stringify(after.colorGrading)) {
    delta.colorGrading = after.colorGrading;
    changes.push("阴影·中间调·高光调色");
  }
  if (JSON.stringify(before.detail) !== JSON.stringify(after.detail)) {
    delta.detail = after.detail;
    changes.push("细节质感");
  }
  if (JSON.stringify(before.effects) !== JSON.stringify(after.effects)) {
    delta.effects = after.effects;
    changes.push("暗角/颗粒");
  }
  if (JSON.stringify(before.geometry) !== JSON.stringify(after.geometry)) {
    delta.geometry = after.geometry;
    changes.push("裁切与校正");
  }
  if (JSON.stringify(before.masks) !== JSON.stringify(after.masks)) {
    delta.masks = after.masks;
    changes.push(`局部调整(${after.masks.length})`);
  }
  if (JSON.stringify(before.spots) !== JSON.stringify(after.spots)) {
    delta.spots = after.spots;
    changes.push(`污点消除(${after.spots.length})`);
  }

  if (changes.length === 0 && !meta.opticalLabSnapshot && !meta.aiProgramSnapshot) {
    return null;
  }

  const autoLabel =
    meta.label ||
    (changes.length > 0 ? changes.slice(0, 2).join(" · ") : "创意效果更新");
  const autoReason =
    meta.reason ||
    (changes.length > 0
      ? `已调整：${changes.join("，")}`
      : "更新了创意工坊或光影重塑效果");

  return {
    id: meta.id ?? `step-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    label: autoLabel,
    reason: autoReason,
    enabled: true,
    strength: 100,
    author: meta.author,
    modelName: meta.modelName,
    toolName: meta.toolName,
    timestamp: meta.timestamp,
    delta,
    baseSnapshot: deepCloneRecipe(before),
    snapshot: deepCloneRecipe(after),
    opticalLabSnapshot: meta.opticalLabSnapshot ? normalizeOpticalLab(meta.opticalLabSnapshot) : undefined,
    aiProgramSnapshot: meta.aiProgramSnapshot,
  };
}

/**
 * 完整无损分镜合成器：
 * 从 baseRecipe（Step 0）出发，依次应用 0..maxSteps 内所有开启的步骤，
 * 完整保留并按比例缩放基础光影、曲线、HSL、色轮、细节、效果、裁切、蒙版（含强度缩放）与污点，
 * 绝不从空默认配方重写丢参数！
 */
export function synthesizeStoryboardRecipe(
  baseRecipe: DevelopRecipe,
  steps: AiWhiteboxStep[],
  maxSteps?: number,
  baseExtras?: {
    opticalLab?: OpticalLabConfig;
    aiProgram?: AiProgramSpec;
  },
): {
  recipe: DevelopRecipe;
  opticalLab?: OpticalLabConfig;
  aiProgram?: AiProgramSpec;
  /** 故事线是否涉及光学层/AI程序变更（用于在回退到 Step 0 或 0% 时显式清空附加层，而非沿用旧值） */
  hasOpticalSteps: boolean;
  hasAiProgramSteps: boolean;
} {
  const out = deepCloneRecipe(baseRecipe);
  const hasOpticalSteps = steps.some((s) => Boolean(s.opticalLabSnapshot));
  const hasAiProgramSteps = steps.some((s) => Boolean(s.aiProgramSnapshot));
  let lastOptical: OpticalLabConfig | undefined = baseExtras?.opticalLab
    ? normalizeOpticalLab(baseExtras.opticalLab)
    : undefined;
  let lastAiProg: AiProgramSpec | undefined = baseExtras?.aiProgram;

  const limit =
    maxSteps === undefined ? steps.length : Math.max(0, Math.min(steps.length, maxSteps));

  for (let i = 0; i < limit; i++) {
    const step = steps[i];
    if (!step.enabled || step.strength <= 0) continue;
    const k = step.strength / 100;

    if (step.opticalLabSnapshot) lastOptical = normalizeOpticalLab(step.opticalLabSnapshot);
    if (step.aiProgramSnapshot) lastAiProg = step.aiProgramSnapshot;

    // 若步骤携带完整的 baseSnapshot + snapshot，按全维度真实差值精确叠加/插值
    if (step.baseSnapshot && step.snapshot) {
      const b = step.baseSnapshot;
      const t = step.snapshot;

      out.exposureEv = Number(clamp(out.exposureEv + (t.exposureEv - b.exposureEv) * k, -4, 4).toFixed(2));
      out.contrast = Math.round(clamp(out.contrast + (t.contrast - b.contrast) * k, -100, 100));
      out.highlights = Math.round(clamp(out.highlights + (t.highlights - b.highlights) * k, -100, 100));
      out.shadows = Math.round(clamp(out.shadows + (t.shadows - b.shadows) * k, -100, 100));
      out.whites = Math.round(clamp(out.whites + (t.whites - b.whites) * k, -100, 100));
      out.blacks = Math.round(clamp(out.blacks + (t.blacks - b.blacks) * k, -100, 100));
      out.tempOffset = Math.round(clamp(out.tempOffset + (t.tempOffset - b.tempOffset) * k, -100, 100));
      out.tintOffset = Math.round(clamp(out.tintOffset + (t.tintOffset - b.tintOffset) * k, -100, 100));
      out.vibrance = Math.round(clamp(out.vibrance + (t.vibrance - b.vibrance) * k, -100, 100));
      out.saturation = Math.round(clamp(out.saturation + (t.saturation - b.saturation) * k, -100, 100));

      if (t.toneMapper !== b.toneMapper) out.toneMapper = t.toneMapper;
      if (t.lutId !== b.lutId || t.lutStrength !== b.lutStrength) {
        out.lutId = t.lutId;
        out.lutStrength = Math.round(clamp(b.lutStrength + (t.lutStrength - b.lutStrength) * k, 0, 100));
      }

      // 曲线
      if (JSON.stringify(b.toneCurve) !== JSON.stringify(t.toneCurve)) {
        out.toneCurve = {
          rgb: lerpCurvePoints(b.toneCurve.rgb, t.toneCurve.rgb, k),
          red: lerpCurvePoints(b.toneCurve.red, t.toneCurve.red, k),
          green: lerpCurvePoints(b.toneCurve.green, t.toneCurve.green, k),
          blue: lerpCurvePoints(b.toneCurve.blue, t.toneCurve.blue, k),
        };
      }

      // 8 色 HSL
      for (const cid of HSL_COLOR_ORDER) {
        out.hsl[cid] = {
          hue: Math.round(clamp(out.hsl[cid].hue + (t.hsl[cid].hue - b.hsl[cid].hue) * k, -100, 100)),
          sat: Math.round(clamp(out.hsl[cid].sat + (t.hsl[cid].sat - b.hsl[cid].sat) * k, -100, 100)),
          lum: Math.round(clamp(out.hsl[cid].lum + (t.hsl[cid].lum - b.hsl[cid].lum) * k, -100, 100)),
        };
      }

      // 3-Way 色轮
      if (JSON.stringify(b.colorGrading) !== JSON.stringify(t.colorGrading)) {
        const blendWheel = (
          bw: DevelopRecipe["colorGrading"]["shadows"],
          tw: DevelopRecipe["colorGrading"]["shadows"],
          ow: DevelopRecipe["colorGrading"]["shadows"],
        ) => ({
          hue: tw.sat > 0 ? tw.hue : ow.hue,
          sat: Math.round(clamp(ow.sat + (tw.sat - bw.sat) * k, 0, 100)),
          lum: Math.round(clamp(ow.lum + (tw.lum - bw.lum) * k, -100, 100)),
        });
        out.colorGrading = {
          shadows: blendWheel(b.colorGrading.shadows, t.colorGrading.shadows, out.colorGrading.shadows),
          midtones: blendWheel(b.colorGrading.midtones, t.colorGrading.midtones, out.colorGrading.midtones),
          highlights: blendWheel(b.colorGrading.highlights, t.colorGrading.highlights, out.colorGrading.highlights),
          global: blendWheel(b.colorGrading.global, t.colorGrading.global, out.colorGrading.global),
          balance: Math.round(clamp(out.colorGrading.balance + (t.colorGrading.balance - b.colorGrading.balance) * k, -100, 100)),
          blending: Math.round(clamp(out.colorGrading.blending + (t.colorGrading.blending - b.colorGrading.blending) * k, 0, 100)),
        };
      }

      // 细节
      out.detail = {
        clarity: Math.round(clamp(out.detail.clarity + (t.detail.clarity - b.detail.clarity) * k, -100, 100)),
        texture: Math.round(clamp(out.detail.texture + (t.detail.texture - b.detail.texture) * k, -100, 100)),
        dehaze: Math.round(clamp(out.detail.dehaze + (t.detail.dehaze - b.detail.dehaze) * k, -100, 100)),
        sharpening: Math.round(clamp(out.detail.sharpening + (t.detail.sharpening - b.detail.sharpening) * k, 0, 150)),
        sharpenRadius: Number(clamp(t.detail.sharpenRadius, 0.5, 3.0).toFixed(2)),
        sharpenMasking: Math.round(clamp(t.detail.sharpenMasking, 0, 100)),
        denoiseLuma: Math.round(clamp(out.detail.denoiseLuma + (t.detail.denoiseLuma - b.detail.denoiseLuma) * k, 0, 100)),
        denoiseColor: Math.round(clamp(out.detail.denoiseColor + (t.detail.denoiseColor - b.detail.denoiseColor) * k, 0, 100)),
      };

      // 光学效果
      out.effects = {
        vignetteAmount: Math.round(clamp(out.effects.vignetteAmount + (t.effects.vignetteAmount - b.effects.vignetteAmount) * k, -100, 100)),
        vignetteMidpoint: t.effects.vignetteMidpoint,
        vignetteRoundness: t.effects.vignetteRoundness,
        vignetteFeather: t.effects.vignetteFeather,
        grainAmount: Math.round(clamp(out.effects.grainAmount + (t.effects.grainAmount - b.effects.grainAmount) * k, 0, 100)),
        grainSize: t.effects.grainSize,
        grainRoughness: t.effects.grainRoughness,
      };

      // 几何裁切（离散几何变更直接保留，不丢失）
      if (JSON.stringify(b.geometry) !== JSON.stringify(t.geometry)) {
        out.geometry = {
          ...t.geometry,
          crop: { ...t.geometry.crop },
          straightenDeg: Number(clamp(b.geometry.straightenDeg + (t.geometry.straightenDeg - b.geometry.straightenDeg) * Math.min(1, k), -45, 45).toFixed(1)),
        };
      }

      // 局部蒙版（完整保留全部层，严禁数据模型 8 层截断；按 k 线性缩放新增/修改层）
      if (JSON.stringify(b.masks) !== JSON.stringify(t.masks)) {
        const baseMap = new Map(b.masks.map((m) => [m.id, m]));
        const nextMasks = t.masks.map((m) => {
          const prevM = baseMap.get(m.id);
          if (!prevM) {
            return scaleMaskLayer(m, k);
          }
          if (JSON.stringify(prevM) !== JSON.stringify(m)) {
            return scaleMaskLayer(m, k, prevM);
          }
          return { ...m, adjustments: { ...m.adjustments } };
        });
        out.masks = nextMasks;
      }

      // 污点消除（完整保留全部点，严禁数据模型 16 点截断）
      if (JSON.stringify(b.spots) !== JSON.stringify(t.spots)) {
        out.spots = t.spots.map((s) => ({
          ...s,
          opacity: Math.round(clamp(s.opacity * Math.min(1, k), 0, 100)),
        }));
      }

      continue;
    }

    // 兼容仅带增量 delta 的步骤（如 AI 工具步骤或导入旧分镜）
    const d = step.delta;
    if (d.exposureEv !== undefined) out.exposureEv = Number(clamp(out.exposureEv + d.exposureEv * k, -4, 4).toFixed(2));
    if (d.contrast !== undefined) out.contrast = Math.round(clamp(out.contrast + d.contrast * k, -100, 100));
    if (d.highlights !== undefined) out.highlights = Math.round(clamp(out.highlights + d.highlights * k, -100, 100));
    if (d.shadows !== undefined) out.shadows = Math.round(clamp(out.shadows + d.shadows * k, -100, 100));
    if (d.whites !== undefined) out.whites = Math.round(clamp(out.whites + d.whites * k, -100, 100));
    if (d.blacks !== undefined) out.blacks = Math.round(clamp(out.blacks + d.blacks * k, -100, 100));
    if (d.tempOffset !== undefined) out.tempOffset = Math.round(clamp(out.tempOffset + d.tempOffset * k, -100, 100));
    if (d.tintOffset !== undefined) out.tintOffset = Math.round(clamp(out.tintOffset + d.tintOffset * k, -100, 100));
    if (d.vibrance !== undefined) out.vibrance = Math.round(clamp(out.vibrance + d.vibrance * k, -100, 100));
    if (d.saturation !== undefined) out.saturation = Math.round(clamp(out.saturation + d.saturation * k, -100, 100));
    if (d.toneMapper !== undefined) out.toneMapper = d.toneMapper;
    if (d.lutId !== undefined) out.lutId = d.lutId;
    if (d.lutStrength !== undefined) out.lutStrength = Math.round(clamp(d.lutStrength * k, 0, 100));
    if (d.toneCurve) {
      out.toneCurve = {
        rgb: lerpCurvePoints(out.toneCurve.rgb, d.toneCurve.rgb, k),
        red: lerpCurvePoints(out.toneCurve.red, d.toneCurve.red, k),
        green: lerpCurvePoints(out.toneCurve.green, d.toneCurve.green, k),
        blue: lerpCurvePoints(out.toneCurve.blue, d.toneCurve.blue, k),
      };
    }
    if (d.hsl) {
      for (const cid of HSL_COLOR_ORDER) {
        const ch = d.hsl[cid];
        if (!ch) continue;
        out.hsl[cid] = {
          hue: Math.round(clamp(out.hsl[cid].hue + ch.hue * k, -100, 100)),
          sat: Math.round(clamp(out.hsl[cid].sat + ch.sat * k, -100, 100)),
          lum: Math.round(clamp(out.hsl[cid].lum + ch.lum * k, -100, 100)),
        };
      }
    }
    if (d.colorGrading) {
      out.colorGrading = {
        ...out.colorGrading,
        ...d.colorGrading,
      };
    }
    if (d.detail) {
      out.detail = {
        ...out.detail,
        clarity: Math.round(clamp(out.detail.clarity + (d.detail.clarity ?? 0) * k, -100, 100)),
        texture: Math.round(clamp(out.detail.texture + (d.detail.texture ?? 0) * k, -100, 100)),
        dehaze: Math.round(clamp(out.detail.dehaze + (d.detail.dehaze ?? 0) * k, -100, 100)),
        sharpening: Math.round(clamp(out.detail.sharpening + (d.detail.sharpening ?? 0) * k, 0, 150)),
        denoiseLuma: Math.round(clamp(out.detail.denoiseLuma + (d.detail.denoiseLuma ?? 0) * k, 0, 100)),
        denoiseColor: Math.round(clamp(out.detail.denoiseColor + (d.detail.denoiseColor ?? 0) * k, 0, 100)),
      };
    }
    if (d.effects) {
      out.effects = {
        ...out.effects,
        vignetteAmount: Math.round(clamp(out.effects.vignetteAmount + (d.effects.vignetteAmount ?? 0) * k, -100, 100)),
        grainAmount: Math.round(clamp(out.effects.grainAmount + (d.effects.grainAmount ?? 0) * k, 0, 100)),
      };
    }
    if (d.geometry) {
      out.geometry = {
        ...out.geometry,
        ...d.geometry,
        crop: d.geometry.crop ? { ...d.geometry.crop } : { ...out.geometry.crop },
      };
    }
    if (d.masks && d.masks.length > 0) {
      const scaled = d.masks.map((m) => scaleMaskLayer(m, k));
      const existingIds = new Set(out.masks.map((m) => m.id));
      for (const sm of scaled) {
        if (existingIds.has(sm.id)) {
          out.masks = out.masks.map((m) => (m.id === sm.id ? sm : m));
        } else {
          out.masks = [...out.masks, sm];
          existingIds.add(sm.id);
        }
      }
    }
    if (d.spots && d.spots.length > 0) {
      const existingSpotIds = new Set(out.spots.map((s) => s.id));
      const appended = d.spots.filter((s) => !existingSpotIds.has(s.id));
      out.spots = [...out.spots, ...appended];
    }
  }

  return {
    recipe: out,
    opticalLab: lastOptical,
    aiProgram: lastAiProg,
    hasOpticalSteps,
    hasAiProgramSteps,
  };
}

// ── 规范 `.alba-flow.json` v2 双向转换（与 Rust `AlbaWorkflow` / `AlbaEditRecipe` 1:1 对齐） ──

export interface CanonicalAlbaFlowV2 {
  schema: "alba-flow/v2";
  exported_at: string;
  persona: string;
  exploration_rate: number;
  /** Rust `AlbaEditRecipe` 规范嵌套结构 */
  recipe: {
    global: {
      exposure_ev: number;
      contrast: number;
      highlights: number;
      shadows: number;
      whites: number;
      blacks: number;
      /** 零偏移时不写入，保留相机原白平衡；非零按 5500 + tempOffset * 35 对齐后端 workflow.rs */
      temp_kelvin?: number;
      tint: number;
      vibrance: number;
      saturation: number;
      tone_mapper: ToneMapperMode;
      clarity: number;
      texture: number;
      dehaze: number;
      sharpening: number;
      sharpen_radius: number;
      sharpen_masking: number;
      denoise_luma: number;
      denoise_color: number;
      vignette_amount: number;
      vignette_midpoint: number;
      vignette_roundness: number;
      vignette_feather: number;
      grain_amount: number;
      grain_size: number;
      grain_roughness: number;
      crop: {
        left: number;
        top: number;
        right: number;
        bottom: number;
      };
      straighten_deg: number;
      perspective_v: number;
      perspective_h: number;
      flip_h: boolean;
      flip_v: boolean;
      lut_id: LutPresetId;
      lut_strength: number;
    };
    tone_curve: DevelopRecipe["toneCurve"];
    hsl: DevelopRecipe["hsl"];
    color_grading: DevelopRecipe["colorGrading"];
    masks: DevelopRecipe["masks"];
    spots: DevelopRecipe["spots"];
  };
  /** Rust `OpticalLabConfig` 规范结构 */
  optical_lab: {
    enabled: boolean;
    film_preset: OpticalLabConfig["filmStock"];
    film_enabled: boolean;
    hd_r: OpticalLabConfig["hdR"];
    hd_g: OpticalLabConfig["hdG"];
    hd_b: OpticalLabConfig["hdB"];
    dir_inhibition: number;
    bokeh_enabled: boolean;
    bokeh_shape: OpticalLabConfig["bokehShape"];
    bokeh_f_stop: number;
    bokeh_focus_x: number;
    bokeh_focus_y: number;
    bokeh_focus_depth: number;
    bokeh_focus_band?: number;
    anamorphic_enabled: boolean;
    anamorphic_tint: OpticalLabConfig["anamorphicTint"];
    anamorphic_strength: number;
    anamorphic_threshold: number;
  };
  ai_program: AiProgramSpec;
  /** 附加 UI 完整元数据，确保 UI 往返 100% 零损耗 */
  ui_recipe: DevelopRecipe;
  ui_optical_lab: OpticalLabConfig;
}

export function buildCanonicalAlbaFlowV2(args: {
  persona: string;
  explorationRate: number;
  recipe: DevelopRecipe;
  opticalLab: OpticalLabConfig;
  aiProgram?: AiProgramSpec | null;
}): CanonicalAlbaFlowV2 {
  const r = normalizeRecipe(args.recipe);
  const opt = normalizeOpticalLab(args.opticalLab);
  const crop = r.geometry.crop;
  const globalBlock: CanonicalAlbaFlowV2["recipe"]["global"] = {
    exposure_ev: r.exposureEv,
    contrast: r.contrast,
    highlights: r.highlights,
    shadows: r.shadows,
    whites: r.whites,
    blacks: r.blacks,
    ...(r.tempOffset !== 0 ? { temp_kelvin: Math.round(5500 + r.tempOffset * 35) } : {}),
    tint: r.tintOffset,
    vibrance: r.vibrance,
    saturation: r.saturation,
    tone_mapper: r.toneMapper,
    clarity: r.detail.clarity,
    texture: r.detail.texture,
    dehaze: r.detail.dehaze,
    sharpening: r.detail.sharpening,
    sharpen_radius: r.detail.sharpenRadius,
    sharpen_masking: r.detail.sharpenMasking,
    denoise_luma: r.detail.denoiseLuma,
    denoise_color: r.detail.denoiseColor,
    vignette_amount: r.effects.vignetteAmount,
    vignette_midpoint: r.effects.vignetteMidpoint,
    vignette_roundness: r.effects.vignetteRoundness,
    vignette_feather: r.effects.vignetteFeather,
    grain_amount: r.effects.grainAmount,
    grain_size: r.effects.grainSize,
    grain_roughness: r.effects.grainRoughness,
    crop: {
      left: Number(crop.x.toFixed(4)),
      top: Number(crop.y.toFixed(4)),
      right: Number(clamp(crop.x + crop.w, 0.05, 1).toFixed(4)),
      bottom: Number(clamp(crop.y + crop.h, 0.05, 1).toFixed(4)),
    },
    straighten_deg: r.geometry.straightenDeg,
    perspective_v: r.geometry.perspectiveV,
    perspective_h: r.geometry.perspectiveH,
    flip_h: r.geometry.flipH,
    flip_v: r.geometry.flipV,
    lut_id: r.lutId,
    lut_strength: r.lutStrength,
  };

  return {
    schema: "alba-flow/v2",
    exported_at: new Date().toISOString(),
    persona: args.persona,
    exploration_rate: args.explorationRate,
    recipe: {
      global: globalBlock,
      tone_curve: r.toneCurve,
      hsl: r.hsl,
      color_grading: r.colorGrading,
      masks: r.masks,
      spots: r.spots,
    },
    optical_lab: {
      enabled: hasActiveOpticalLab(opt),
      film_preset: opt.filmStock,
      film_enabled: opt.enabled,
      hd_r: { ...opt.hdR },
      hd_g: { ...opt.hdG },
      hd_b: { ...opt.hdB },
      dir_inhibition: opt.dirInhibition,
      bokeh_enabled: opt.bokehEnabled,
      bokeh_shape: opt.bokehShape,
      bokeh_f_stop: opt.bokehFStop,
      bokeh_focus_x: opt.bokehFocusX,
      bokeh_focus_y: opt.bokehFocusY,
      bokeh_focus_depth: opt.bokehFocusDepth,
      bokeh_focus_band: opt.bokehFocusBand,
      anamorphic_enabled: opt.anamorphicEnabled,
      anamorphic_tint: opt.anamorphicTint,
      anamorphic_strength: opt.anamorphicStrength,
      anamorphic_threshold: opt.anamorphicThreshold,
    },
    ai_program: args.aiProgram && Object.keys(args.aiProgram).length > 0 ? args.aiProgram : {},
    ui_recipe: deepCloneRecipe(r),
    ui_optical_lab: opt,
  };
}

/** 兼容解析规范嵌套 Rust v2 与旧版扁平 UI `.alba-flow.json` */
export function parseAlbaFlowPackage(raw: unknown): {
  recipe: DevelopRecipe;
  opticalLab?: OpticalLabConfig;
  aiProgram?: AiProgramSpec;
  persona?: string;
  explorationRate?: number;
} | null {
  if (!raw || typeof raw !== "object") return null;
  const obj = raw as Record<string, unknown>;

  let recipe: DevelopRecipe | null = null;
  if (obj.ui_recipe && typeof obj.ui_recipe === "object") {
    recipe = normalizeRecipe(obj.ui_recipe as Partial<DevelopRecipe>);
  } else if (obj.recipe && typeof obj.recipe === "object") {
    const recObj = obj.recipe as Record<string, unknown>;
    if (recObj.global && typeof recObj.global === "object") {
      // Rust 规范嵌套格式
      const g = recObj.global as Record<string, unknown>;
      const base = cloneDefaultRecipe();
      const cObj = g.crop as Record<string, number> | undefined;
      const crop =
        cObj && typeof cObj.left === "number" && typeof cObj.right === "number"
          ? {
              x: clamp(cObj.left, 0, 0.95),
              y: clamp(cObj.top ?? 0, 0, 0.95),
              w: clamp(cObj.right - cObj.left, 0.05, 1),
              h: clamp((cObj.bottom ?? 1) - (cObj.top ?? 0), 0.05, 1),
            }
          : base.geometry.crop;

      recipe = normalizeRecipe({
        ...base,
        exposureEv: typeof g.exposure_ev === "number" ? g.exposure_ev : 0,
        contrast: typeof g.contrast === "number" ? g.contrast : 0,
        highlights: typeof g.highlights === "number" ? g.highlights : 0,
        shadows: typeof g.shadows === "number" ? g.shadows : 0,
        whites: typeof g.whites === "number" ? g.whites : 0,
        blacks: typeof g.blacks === "number" ? g.blacks : 0,
        tempOffset:
          typeof g.temp_kelvin === "number"
            ? Math.round(clamp((g.temp_kelvin - 5500) / 35, -100, 100))
            : typeof g.temp_offset === "number"
              ? g.temp_offset
              : 0,
        tintOffset: typeof g.tint === "number" ? g.tint : 0,
        vibrance: typeof g.vibrance === "number" ? g.vibrance : 0,
        saturation: typeof g.saturation === "number" ? g.saturation : 0,
        toneMapper: (typeof g.tone_mapper === "string" ? g.tone_mapper : "agx") as ToneMapperMode,
        lutId: (typeof g.lut_id === "string" ? g.lut_id : "none") as LutPresetId,
        lutStrength: typeof g.lut_strength === "number" ? g.lut_strength : 0,
        toneCurve: (recObj.tone_curve as DevelopRecipe["toneCurve"]) ?? base.toneCurve,
        hsl: (recObj.hsl as DevelopRecipe["hsl"]) ?? base.hsl,
        colorGrading: (recObj.color_grading as DevelopRecipe["colorGrading"]) ?? base.colorGrading,
        detail: {
          ...base.detail,
          clarity: typeof g.clarity === "number" ? g.clarity : 0,
          texture: typeof g.texture === "number" ? g.texture : 0,
          dehaze: typeof g.dehaze === "number" ? g.dehaze : 0,
          sharpening: typeof g.sharpening === "number" ? g.sharpening : 0,
          sharpenRadius: typeof g.sharpen_radius === "number" ? g.sharpen_radius : 1.0,
          sharpenMasking: typeof g.sharpen_masking === "number" ? g.sharpen_masking : 20,
          denoiseLuma: typeof g.denoise_luma === "number" ? g.denoise_luma : 0,
          denoiseColor: typeof g.denoise_color === "number" ? g.denoise_color : 0,
        },
        effects: {
          ...base.effects,
          vignetteAmount: typeof g.vignette_amount === "number" ? g.vignette_amount : 0,
          vignetteMidpoint: typeof g.vignette_midpoint === "number" ? g.vignette_midpoint : 50,
          vignetteRoundness: typeof g.vignette_roundness === "number" ? g.vignette_roundness : 0,
          vignetteFeather: typeof g.vignette_feather === "number" ? g.vignette_feather : 50,
          grainAmount: typeof g.grain_amount === "number" ? g.grain_amount : 0,
          grainSize: typeof g.grain_size === "number" ? g.grain_size : 35,
          grainRoughness: typeof g.grain_roughness === "number" ? g.grain_roughness : 50,
        },
        geometry: {
          ...base.geometry,
          crop,
          straightenDeg: typeof g.straighten_deg === "number" ? g.straighten_deg : 0,
          perspectiveV: typeof g.perspective_v === "number" ? g.perspective_v : 0,
          perspectiveH: typeof g.perspective_h === "number" ? g.perspective_h : 0,
          flipH: Boolean(g.flip_h),
          flipV: Boolean(g.flip_v),
        },
        masks: Array.isArray(recObj.masks) ? (recObj.masks as DevelopRecipe["masks"]) : [],
        spots: Array.isArray(recObj.spots) ? (recObj.spots as DevelopRecipe["spots"]) : [],
      });
    } else {
      // 旧扁平 UI 格式
      recipe = normalizeRecipe(recObj as Partial<DevelopRecipe>);
    }
  }

  if (!recipe) return null;

  let opticalLab: OpticalLabConfig | undefined;
  if (obj.ui_optical_lab && typeof obj.ui_optical_lab === "object") {
    opticalLab = normalizeOpticalLab(obj.ui_optical_lab as Partial<OpticalLabConfig>);
  } else if (obj.opticalLab && typeof obj.opticalLab === "object") {
    opticalLab = normalizeOpticalLab(obj.opticalLab as Partial<OpticalLabConfig>);
  } else if (obj.optical_lab && typeof obj.optical_lab === "object") {
    const o = obj.optical_lab as Record<string, unknown>;
    opticalLab = normalizeOpticalLab({
      ...DEFAULT_OPTICAL_LAB,
      enabled: Boolean(o.film_enabled ?? o.enabled),
      filmStock: (o.film_preset ?? o.film_stock ?? DEFAULT_OPTICAL_LAB.filmStock) as OpticalLabConfig["filmStock"],
      hdR: (o.hd_r as OpticalLabConfig["hdR"]) ?? DEFAULT_OPTICAL_LAB.hdR,
      hdG: (o.hd_g as OpticalLabConfig["hdG"]) ?? DEFAULT_OPTICAL_LAB.hdG,
      hdB: (o.hd_b as OpticalLabConfig["hdB"]) ?? DEFAULT_OPTICAL_LAB.hdB,
      dirInhibition: typeof o.dir_inhibition === "number" ? o.dir_inhibition : DEFAULT_OPTICAL_LAB.dirInhibition,
      bokehEnabled: Boolean(o.bokeh_enabled),
      bokehShape: (o.bokeh_shape as OpticalLabConfig["bokehShape"]) ?? DEFAULT_OPTICAL_LAB.bokehShape,
      bokehFStop: typeof o.bokeh_f_stop === "number" ? o.bokeh_f_stop : DEFAULT_OPTICAL_LAB.bokehFStop,
      bokehFocusX: typeof o.bokeh_focus_x === "number" ? o.bokeh_focus_x : 0.5,
      bokehFocusY: typeof o.bokeh_focus_y === "number" ? o.bokeh_focus_y : 0.5,
      bokehFocusDepth: typeof o.bokeh_focus_depth === "number" ? o.bokeh_focus_depth : DEFAULT_OPTICAL_LAB.bokehFocusDepth,
      bokehFocusBand: typeof o.bokeh_focus_band === "number" ? o.bokeh_focus_band : DEFAULT_OPTICAL_LAB.bokehFocusBand,
      anamorphicEnabled: Boolean(o.anamorphic_enabled),
      anamorphicTint: (o.anamorphic_tint as OpticalLabConfig["anamorphicTint"]) ?? DEFAULT_OPTICAL_LAB.anamorphicTint,
      anamorphicStrength: typeof o.anamorphic_strength === "number" ? o.anamorphic_strength : DEFAULT_OPTICAL_LAB.anamorphicStrength,
      anamorphicThreshold: typeof o.anamorphic_threshold === "number" ? o.anamorphic_threshold : DEFAULT_OPTICAL_LAB.anamorphicThreshold,
    });
  }

  const aiProgram = (obj.ai_program ?? obj.aiProgram) as AiProgramSpec | undefined;
  const persona = typeof obj.persona === "string" ? obj.persona : undefined;
  const explorationRate =
    typeof obj.exploration_rate === "number"
      ? obj.exploration_rate
      : typeof obj.explorationRate === "number"
        ? obj.explorationRate
        : undefined;

  return { recipe, opticalLab, aiProgram, persona, explorationRate };
}

// ── 真实个人美学品味雷达与反茧房探索采样 ──

export interface PersonalTasteProfile {
  /** 6 轴跨图个人品味向量 [曝光, 反差, 色温, 色彩张力, 大气柔晕, 质感锐度]，范围 0..1 */
  axes: [number, number, number, number, number, number];
  sampleCount: number;
  adoptedCounts: Record<string, number>;
  summary: string;
}

export function recipeToSixAxes(r: DevelopRecipe, opt?: OpticalLabConfig): [number, number, number, number, number, number] {
  const exp = clamp(0.5 + r.exposureEv * 0.22, 0.08, 0.96);
  const con = clamp(0.5 + (r.contrast + (r.highlights < 0 ? 12 : 0)) * 0.0055, 0.08, 0.96);
  const tmp = clamp(0.5 + r.tempOffset * 0.007, 0.08, 0.96);
  const sat = clamp(0.5 + (r.saturation * 0.6 + r.vibrance * 0.5) * 0.006, 0.08, 0.96);
  const atm = clamp(
    0.3 +
      (r.effects.grainAmount * 0.005) +
      (Math.abs(r.effects.vignetteAmount) * 0.004) +
      (r.detail.dehaze < 0 ? Math.abs(r.detail.dehaze) * 0.005 : 0) +
      (opt?.enabled ? 0.16 : 0),
    0.08,
    0.96,
  );
  const shp = clamp(0.45 + (r.detail.clarity * 0.5 + r.detail.sharpening * 0.4 + r.detail.texture * 0.3) * 0.0045, 0.08, 0.96);
  return [exp, con, tmp, sat, atm, shp];
}

export interface UserTasteVote {
  rating?: number;
  flag?: PhotoFlag;
}

export function computePersonalTasteProfile(
  photos: PhotoAsset[],
  adoptedStyleIds: string[],
  userVotes?: Record<string, UserTasteVote>,
): PersonalTasteProfile {
  // 严禁把内置演示样片或自动选片初始星标计入个人品味；仅统计用户真实主动评分/标旗的样本！
  const favored = photos.filter((p) => {
    if (p.trashedAt) return false;
    if (userVotes) {
      const vote = userVotes[p.id];
      if (!vote) return false;
      return (typeof vote.rating === "number" && vote.rating >= 4) || vote.flag === "pick";
    }
    if (p.isDemoSample) return false;
    return p.rating >= 4 || p.flag === "pick";
  });
  const adoptedCounts: Record<string, number> = {};
  for (const id of adoptedStyleIds) {
    adoptedCounts[id] = (adoptedCounts[id] ?? 0) + 1;
  }

  if (favored.length === 0) {
    return {
      axes: [0.52, 0.54, 0.52, 0.54, 0.42, 0.56],
      sampleCount: 0,
      adoptedCounts,
      summary: "还没有收藏或打高分的照片，当前以默认风格起步（给照片打 4–5 星或采纳风格后会自动学习）",
    };
  }

  const acc: [number, number, number, number, number, number] = [0, 0, 0, 0, 0, 0];
  let totalWeight = 0;
  for (const p of favored) {
    const br = p.branches.find((b) => b.id === p.activeBranchId) ?? p.branches[0];
    if (!br) continue;
    const w = (p.rating >= 5 ? 1.5 : p.rating >= 4 ? 1.1 : 0.8) + (p.flag === "pick" ? 0.5 : 0);
    const v = recipeToSixAxes(br.recipe, br.opticalLab);
    for (let i = 0; i < 6; i++) acc[i] += v[i] * w;
    totalWeight += w;
  }

  const axes = acc.map((s) => Number(clamp(s / Math.max(0.01, totalWeight), 0.1, 0.96).toFixed(3))) as [
    number,
    number,
    number,
    number,
    number,
    number,
  ];
  const warmLabel = axes[2] > 0.58 ? "偏暖琥珀" : axes[2] < 0.42 ? "偏冷清冽" : "中性均衡";
  const conLabel = axes[1] > 0.62 ? "硬朗反差" : axes[1] < 0.42 ? "柔和空气" : "自然层次";
  return {
    axes,
    sampleCount: favored.length,
    adoptedCounts,
    summary: `已学习 ${favored.length} 张高分/留用照片与 ${adoptedStyleIds.length} 次风格采纳（偏好：${warmLabel} · ${conLabel}）`,
  };
}

/** 根据个人偏好 + 探索比例（0% 贴近高频偏好 ↔ 100% 跨风格大胆探索）稳定排序并微调 6 流派候选 */
export function rankLookVariantsWithExploration(
  variants: LookVariant[],
  profile: PersonalTasteProfile,
  explorationRate: number, // 0..100
): Array<LookVariant & { matchScore: number; explorationNote: string }> {
  const explore = clamp(explorationRate / 100, 0, 1);

  const scored = variants.map((v, idx) => {
    const vAxes = recipeToSixAxes(v.recipe);
    let distSq = 0;
    for (let i = 0; i < 6; i++) {
      const diff = vAxes[i] - profile.axes[i];
      distSq += diff * diff;
    }
    const dist = Math.sqrt(distSq / 6); // 0..0.9
    const affinity = 1 - dist;
    const adoptBonus = Math.min(0.25, (profile.adoptedCounts[v.id] ?? 0) * 0.08);
    const personalScore = affinity + adoptBonus;

    // 探索度 0% -> 偏好最高分排前；探索度 100% -> 距离个人舒适区最远/未采纳过的流派优先！
    const noveltyScore = dist + (profile.adoptedCounts[v.id] ? -0.15 : 0.12) + ((idx % 3) * 0.015);
    const combined = personalScore * (1 - explore) + noveltyScore * explore;

    const note =
      profile.sampleCount === 0
        ? "默认参考"
        : explore >= 0.7
          ? dist > 0.16
            ? "大胆风格推荐"
            : "轻度风格变化"
          : explore <= 0.3
            ? "贴合个人偏好"
            : "偏好与创意均衡";

    return {
      ...v,
      matchScore: profile.sampleCount === 0 ? 0 : Math.round(clamp(combined * 100, 10, 99)),
      explorationNote: note,
      _sortKey: combined,
    };
  });

  scored.sort((a, b) => b._sortKey - a._sortKey);
  return scored.map(({ _sortKey: _, ...rest }) => rest);
}

// ── 脱敏反馈工具（覆盖同行多次敏感信息与含空格 Windows/UNC/Unix 绝对路径） ──

function redactPathsWithSpaces(text: string): string {
  // 按行处理，精确识别 Windows 盘符路径、UNC 路径与 Unix 家目录路径（完整遮罩含空格目录与文件名）
  const lines = text.split("\n");
  const pathStartRe =
    /(?:(?<=^|[\s"'`([{:：，,;；=])(?:[A-Za-z]:[\\/]|\\\\[A-Za-z0-9._-]+\\|\/(?:Users|home|Volumes|mnt)\/))/g;

  const redactedLines = lines.map((line) => {
    let out = "";
    let cursor = 0;
    pathStartRe.lastIndex = 0;

    let m: RegExpExecArray | null;
    while ((m = pathStartRe.exec(line)) !== null) {
      const start = m.index;
      if (start < cursor) continue;

      const prevChar = start > 0 ? line[start - 1] : "";
      const quoteChar = prevChar === '"' || prevChar === "'" || prevChar === "`" ? prevChar : null;

      let end = start + m[0].length;
      if (quoteChar) {
        // 引号包裹路径：直到对应闭合引号
        while (end < line.length && line[end] !== quoteChar && line[end] !== "\r") {
          end++;
        }
      } else {
        // 非引号路径：持续吞并路径段，允许目录名与带扩展名文件名中包含空格
        while (end < line.length) {
          const ch = line[end];
          // 硬分隔符（含中英文标点与括号）
          if (/[\r\n"'`<>|,;()[\]{}，。；：！？（）【】]/.test(ch)) {
            break;
          }
          if (ch === " " || ch === "\t") {
            const rest = line.slice(end + 1);
            // 遇到新路径起点、常见敏感键或常见英文介词/连接词时结束当前路径
            if (
              /^(?:[A-Za-z]:[\\/]|\\\\[A-Za-z0-9._-]+\\|\/(?:Users|home|Volumes|mnt)\/|(?:api[_-]?key|token|secret|password)\s*[:=]|Bearer\s+|(?:to|from|with|at|in|for|on|and|or|->|=>)\b)/i.test(
                rest,
              )
            ) {
              break;
            }
            // 判断空格后是否仍属于同一路径：
            // 1) 后续在硬分隔符之前还出现路径分隔符 \ 或 /（如 "Some Name\private.nef"）
            // 2) 后续紧跟合法文件名+扩展名（如 "My Photo.nef"）
            // 3) 若之前已遇到带扩展名结尾，且空格后不再有路径分隔符，则停止
            const soFar = line.slice(start, end);
            const alreadyHasExt = /\.[A-Za-z0-9]{1,8}$/.test(soFar);
            const untilDelim = rest.split(/[\r\n"'`<>|,;()[\]{}，。；：！？（）【】]/)[0] ?? "";
            const hasMoreSlash = /[\\/]/.test(untilDelim);
            const looksLikeSpacedFile =
              !alreadyHasExt &&
              /^[A-Za-z0-9._\u4e00-\u9fff-]+(?:\s+[A-Za-z0-9._\u4e00-\u9fff-]+){0,3}\.[A-Za-z0-9]{1,8}(?=$|[\s"'`<>|,;()[\]{}，。；：！？（）【】])/.test(
                rest,
              );
            const looksLikeTrailingFolderWord =
              !alreadyHasExt &&
              /^[A-Za-z0-9._\u4e00-\u9fff-]+(?:\s+[A-Za-z0-9._\u4e00-\u9fff-]+){0,2}$/.test(
                untilDelim.trim(),
              );
            if (!hasMoreSlash && !looksLikeSpacedFile && !looksLikeTrailingFolderWord) {
              break;
            }
          }
          end++;
        }
        // 去掉末尾误吞的空白
        while (end > start && (line[end - 1] === " " || line[end - 1] === "\t")) {
          end--;
        }
      }

      out += line.slice(cursor, start) + "[REDACTED_PATH]";
      cursor = end;
      pathStartRe.lastIndex = end;
    }

    out += line.slice(cursor);
    return out;
  });

  return redactedLines.join("\n");
}

export function sanitizeFeedbackText(input: string): string {
  const tokensMasked = input
    // API keys / tokens（全局多处替换，绝不只替换同行第一个）
    .replace(/\b(sk-[A-Za-z0-9_-]{8,}|AIza[0-9A-Za-z_-]{12,}|ghp_[A-Za-z0-9]{12,}|gho_[A-Za-z0-9]{12,}|xox[baprs]-[A-Za-z0-9-]{8,})/g, "[REDACTED_TOKEN]")
    .replace(/(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}/gi, "$1[REDACTED_TOKEN]")
    .replace(/((?:api[_-]?key|token|secret|password)\s*[:=]\s*["']?)[^\s"',;]+/gi, "$1[REDACTED]");
  return redactPathsWithSpaces(tokensMasked);
}
