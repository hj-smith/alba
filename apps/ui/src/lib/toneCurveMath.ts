import type { CurvePoint, ToneCurveConfig } from "../types/alba";

/**
 * Fritsch-Carlson 三次单调 Hermite 样条插值（Monotone Cubic Hermite Spline）
 * 保证曲线保形、无过冲震荡，与专业暗房（Lightroom / Capture One）曲线行为一致。
 */
export function evaluateMonotoneSpline(points: CurvePoint[], x: number): number {
  if (!points || points.length === 0) return x;
  const sorted = [...points].sort((a, b) => a.x - b.x);
  const n = sorted.length;
  if (n === 1) return Math.max(0, Math.min(1, sorted[0].y));
  if (x <= sorted[0].x) return Math.max(0, Math.min(1, sorted[0].y));
  if (x >= sorted[n - 1].x) return Math.max(0, Math.min(1, sorted[n - 1].y));

  // 计算段距与割线斜率
  const h: number[] = new Array(n - 1);
  const d: number[] = new Array(n - 1);
  for (let i = 0; i < n - 1; i++) {
    h[i] = Math.max(1e-5, sorted[i + 1].x - sorted[i].x);
    d[i] = (sorted[i + 1].y - sorted[i].y) / h[i];
  }

  // 初始切线斜率
  const m: number[] = new Array(n);
  m[0] = d[0];
  m[n - 1] = d[n - 2];
  for (let i = 1; i < n - 1; i++) {
    if (d[i - 1] * d[i] <= 0) {
      m[i] = 0;
    } else {
      const w1 = 2 * h[i] + h[i - 1];
      const w2 = h[i] + 2 * h[i - 1];
      m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i]);
    }
  }

  // Fritsch-Carlson 单调约束修正
  for (let i = 0; i < n - 1; i++) {
    if (Math.abs(d[i]) < 1e-6) {
      m[i] = 0;
      m[i + 1] = 0;
    } else {
      const alpha = m[i] / d[i];
      const beta = m[i + 1] / d[i];
      const norm2 = alpha * alpha + beta * beta;
      if (norm2 > 9) {
        const tau = 3 / Math.sqrt(norm2);
        m[i] = tau * alpha * d[i];
        m[i + 1] = tau * beta * d[i];
      }
    }
  }

  // 定位所在区间
  let seg = 0;
  for (let i = 0; i < n - 1; i++) {
    if (x >= sorted[i].x && x <= sorted[i + 1].x) {
      seg = i;
      break;
    }
  }

  const t = (x - sorted[seg].x) / h[seg];
  const t2 = t * t;
  const t3 = t2 * t;
  const h00 = 2 * t3 - 3 * t2 + 1;
  const h10 = t3 - 2 * t2 + t;
  const h01 = -2 * t3 + 3 * t2;
  const h11 = t3 - t2;

  const y =
    h00 * sorted[seg].y +
    h10 * h[seg] * m[seg] +
    h01 * sorted[seg + 1].y +
    h11 * h[seg] * m[seg + 1];

  return Math.max(0, Math.min(1, y));
}

export function isToneCurveIdentity(curve: ToneCurveConfig): boolean {
  const check = (pts: CurvePoint[]) => {
    if (pts.length !== 2) return false;
    return (
      Math.abs(pts[0].x) < 1e-4 &&
      Math.abs(pts[0].y) < 1e-4 &&
      Math.abs(pts[1].x - 1) < 1e-4 &&
      Math.abs(pts[1].y - 1) < 1e-4
    );
  };
  return (
    check(curve.rgb) &&
    check(curve.red) &&
    check(curve.green) &&
    check(curve.blue)
  );
}

/**
 * 将 4 通道色调曲线烘焙为 256×1 RGBA8 查找表：
 * R = 红通道曲线, G = 绿通道曲线, B = 蓝通道曲线, A = 总亮度 RGB 曲线
 */
export function bakeToneCurveLut256(curve: ToneCurveConfig): Uint8Array {
  const out = new Uint8Array(256 * 4);
  for (let i = 0; i < 256; i++) {
    const x = i / 255;
    const yr = evaluateMonotoneSpline(curve.red, x);
    const yg = evaluateMonotoneSpline(curve.green, x);
    const yb = evaluateMonotoneSpline(curve.blue, x);
    const ya = evaluateMonotoneSpline(curve.rgb, x);
    const idx = i * 4;
    out[idx] = Math.round(yr * 255);
    out[idx + 1] = Math.round(yg * 255);
    out[idx + 2] = Math.round(yb * 255);
    out[idx + 3] = Math.round(ya * 255);
  }
  return out;
}

export type ToneCurvePresetId = "linear" | "soft-contrast" | "film-fade" | "strong-contrast";

export const TONE_CURVE_PRESETS: Record<
  ToneCurvePresetId,
  { label: string; rgb: CurvePoint[] }
> = {
  linear: {
    label: "默认",
    rgb: [
      { x: 0, y: 0 },
      { x: 1, y: 1 },
    ],
  },
  "soft-contrast": {
    label: "柔和对比",
    rgb: [
      { x: 0, y: 0 },
      { x: 0.25, y: 0.21 },
      { x: 0.5, y: 0.5 },
      { x: 0.75, y: 0.79 },
      { x: 1, y: 1 },
    ],
  },
  "film-fade": {
    label: "胶片褪黑",
    rgb: [
      { x: 0, y: 0.08 },
      { x: 0.22, y: 0.22 },
      { x: 0.52, y: 0.52 },
      { x: 0.78, y: 0.8 },
      { x: 1, y: 0.96 },
    ],
  },
  "strong-contrast": {
    label: "强对比",
    rgb: [
      { x: 0, y: 0 },
      { x: 0.22, y: 0.14 },
      { x: 0.5, y: 0.5 },
      { x: 0.78, y: 0.87 },
      { x: 1, y: 1 },
    ],
  },
};
