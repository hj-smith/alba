import React, { useMemo, useRef, useState } from "react";
import { RotateCcw } from "lucide-react";
import {
  evaluateMonotoneSpline,
  TONE_CURVE_PRESETS,
  type ToneCurvePresetId,
} from "../lib/toneCurveMath";
import {
  DEFAULT_TONE_CURVE,
  type CurvePoint,
  type HistogramStats,
  type ToneCurveChannel,
  type ToneCurveConfig,
} from "../types/alba";

interface ToneCurveEditorProps {
  curve: ToneCurveConfig;
  histogram: HistogramStats;
  onChange: (next: ToneCurveConfig) => void;
}

const CHANNEL_META: Record<
  ToneCurveChannel,
  { label: string; stroke: string; glow: string; histFill: string }
> = {
  rgb: {
    label: "综合",
    stroke: "#ececef",
    glow: "rgba(236, 236, 239, 0.35)",
    histFill: "rgba(220, 220, 230, 0.16)",
  },
  red: {
    label: "红",
    stroke: "#e8635a",
    glow: "rgba(232, 99, 90, 0.38)",
    histFill: "rgba(232, 99, 90, 0.24)",
  },
  green: {
    label: "绿",
    stroke: "#5ec87e",
    glow: "rgba(94, 200, 126, 0.38)",
    histFill: "rgba(94, 200, 126, 0.24)",
  },
  blue: {
    label: "蓝",
    stroke: "#5ca0eb",
    glow: "rgba(92, 160, 235, 0.38)",
    histFill: "rgba(92, 160, 235, 0.24)",
  },
};

function buildCurvePath(points: CurvePoint[], width: number, height: number): string {
  const samples = 80;
  let d = "";
  for (let i = 0; i <= samples; i++) {
    const xNorm = i / samples;
    const yNorm = evaluateMonotoneSpline(points, xNorm);
    const sx = xNorm * width;
    const sy = (1 - yNorm) * height;
    d += `${i === 0 ? "M" : " L"} ${sx.toFixed(1)} ${sy.toFixed(1)}`;
  }
  return d;
}

function buildHistPath(bins: number[], width: number, height: number): string {
  if (!bins.length) return "";
  const step = width / (bins.length - 1);
  let d = `M 0 ${height}`;
  for (let i = 0; i < bins.length; i++) {
    const x = i * step;
    const y = height - bins[i] * (height * 0.72);
    d += ` L ${x.toFixed(1)} ${y.toFixed(1)}`;
  }
  d += ` L ${width} ${height} Z`;
  return d;
}

export const ToneCurveEditor: React.FC<ToneCurveEditorProps> = ({
  curve,
  histogram,
  onChange,
}) => {
  const [channel, setChannel] = useState<ToneCurveChannel>("rgb");
  const [selectedIdx, setSelectedIdx] = useState<number | null>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const draggingIdxRef = useRef<number | null>(null);

  const width = 248;
  const height = 160;
  const points = curve[channel];
  const meta = CHANNEL_META[channel];

  const histBins = useMemo(() => {
    if (channel === "red") return histogram.binsR;
    if (channel === "green") return histogram.binsG;
    if (channel === "blue") return histogram.binsB;
    return histogram.binsR.map((r, i) =>
      Math.min(1, r * 0.3 + (histogram.binsG[i] ?? 0) * 0.55 + (histogram.binsB[i] ?? 0) * 0.15),
    );
  }, [channel, histogram]);

  const updatePoints = (nextPts: CurvePoint[]) => {
    const sorted = [...nextPts].sort((a, b) => a.x - b.x);
    onChange({
      ...curve,
      [channel]: sorted,
    });
  };

  const clientToNorm = (clientX: number, clientY: number): { x: number; y: number } => {
    const rect = svgRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0 || rect.height <= 0) return { x: 0.5, y: 0.5 };
    const x = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    const y = Math.max(0, Math.min(1, 1 - (clientY - rect.top) / rect.height));
    return { x: Number(x.toFixed(3)), y: Number(y.toFixed(3)) };
  };

  const handleSvgPointerDown = (e: React.PointerEvent<SVGSVGElement>) => {
    if (e.button !== 0) return;
    const pt = clientToNorm(e.clientX, e.clientY);

    // 检测是否命中已有控制点
    let hitIdx = -1;
    let bestDist = 0.065;
    for (let i = 0; i < points.length; i++) {
      const dist = Math.hypot(points[i].x - pt.x, points[i].y - pt.y);
      if (dist < bestDist) {
        bestDist = dist;
        hitIdx = i;
      }
    }

    if (hitIdx >= 0) {
      draggingIdxRef.current = hitIdx;
      setSelectedIdx(hitIdx);
      e.currentTarget.setPointerCapture(e.pointerId);
      return;
    }

    // 未命中点时：在曲线附近点击直接新增控制点并立即开始拖动
    if (points.length < 12) {
      const next = [...points, pt].sort((a, b) => a.x - b.x);
      const insertedIdx = next.findIndex((p) => p === pt);
      updatePoints(next);
      draggingIdxRef.current = insertedIdx;
      setSelectedIdx(insertedIdx);
      e.currentTarget.setPointerCapture(e.pointerId);
    }
  };

  const handleSvgPointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    const idx = draggingIdxRef.current;
    if (idx === null || idx < 0 || idx >= points.length) return;
    const pt = clientToNorm(e.clientX, e.clientY);

    const next = points.map((p, i) => {
      if (i !== idx) return p;
      // 端点锁定 x=0 或 x=1（或允许横向微缩黑/白场但保持单调不交叉）
      const minX = i === 0 ? 0 : points[i - 1].x + 0.025;
      const maxX = i === points.length - 1 ? 1 : points[i + 1].x - 0.025;
      const lockedX =
        i === 0
          ? Math.max(0, Math.min(0.35, pt.x < 0.03 ? 0 : pt.x))
          : i === points.length - 1
            ? Math.min(1, Math.max(0.65, pt.x > 0.97 ? 1 : pt.x))
            : Math.max(minX, Math.min(maxX, pt.x));
      return { x: Number(lockedX.toFixed(3)), y: pt.y };
    });
    onChange({ ...curve, [channel]: next });
  };

  const handleSvgPointerUp = () => {
    draggingIdxRef.current = null;
  };

  const handleDoubleClick = (e: React.MouseEvent<SVGSVGElement>) => {
    const pt = clientToNorm(e.clientX, e.clientY);
    if (points.length >= 12) return;
    // 如果距离已有中间点很近则不重复添加
    if (points.some((p) => Math.hypot(p.x - pt.x, p.y - pt.y) < 0.04)) return;
    const next = [...points, pt].sort((a, b) => a.x - b.x);
    updatePoints(next);
    setSelectedIdx(next.findIndex((p) => p === pt));
  };

  const handlePointContextMenu = (e: React.MouseEvent, idx: number) => {
    e.preventDefault();
    e.stopPropagation();
    // 端点保留，仅删除中间控制点；右键端点则归位
    if (idx === 0) {
      const next = points.map((p, i) => (i === 0 ? { x: 0, y: 0 } : p));
      updatePoints(next);
      return;
    }
    if (idx === points.length - 1) {
      const next = points.map((p, i) => (i === points.length - 1 ? { x: 1, y: 1 } : p));
      updatePoints(next);
      return;
    }
    const next = points.filter((_, i) => i !== idx);
    updatePoints(next);
    setSelectedIdx(null);
  };

  const applyPreset = (presetId: ToneCurvePresetId) => {
    const preset = TONE_CURVE_PRESETS[presetId];
    onChange({
      ...curve,
      [channel]: preset.rgb.map((p) => ({ ...p })),
    });
    setSelectedIdx(null);
  };

  const resetAllChannels = () => {
    onChange({
      rgb: DEFAULT_TONE_CURVE.rgb.map((p) => ({ ...p })),
      red: DEFAULT_TONE_CURVE.red.map((p) => ({ ...p })),
      green: DEFAULT_TONE_CURVE.green.map((p) => ({ ...p })),
      blue: DEFAULT_TONE_CURVE.blue.map((p) => ({ ...p })),
    });
    setSelectedIdx(null);
  };

  const activePoint =
    selectedIdx !== null && selectedIdx < points.length ? points[selectedIdx] : null;

  return (
    <div className="space-y-2" data-testid="tone-curve-editor">
      {/* 通道切换与归零 */}
      <div className="flex items-center justify-between gap-1">
        <div
          className="flex items-center gap-0.5 rounded-md p-0.5"
          style={{ background: "var(--alba-surface)" }}
        >
          {(["rgb", "red", "green", "blue"] as ToneCurveChannel[]).map((ch) => {
            const active = channel === ch;
            const chPts = curve[ch];
            const chModified =
              chPts.length > 2 ||
              Math.abs(chPts[0].y) > 0.005 ||
              Math.abs(chPts[chPts.length - 1].y - 1) > 0.005 ||
              Math.abs(chPts[0].x) > 0.005 ||
              Math.abs(chPts[chPts.length - 1].x - 1) > 0.005;
            return (
              <button
                key={ch}
                type="button"
                data-testid={`curve-channel-${ch}`}
                onClick={() => {
                  setChannel(ch);
                  setSelectedIdx(null);
                }}
                className="flex items-center gap-1 rounded px-2 py-0.5 text-[10px] font-medium transition-colors"
                style={{
                  background: active ? "var(--alba-accent-soft)" : "transparent",
                  color: active ? CHANNEL_META[ch].stroke : "var(--alba-muted)",
                }}
              >
                <span
                  className="inline-block h-1.5 w-1.5 rounded-full"
                  style={{
                    background: CHANNEL_META[ch].stroke,
                    opacity: chModified || active ? 1 : 0.4,
                  }}
                />
                {CHANNEL_META[ch].label}
              </button>
            );
          })}
        </div>

        <button
          type="button"
          onClick={resetAllChannels}
          title="重置全部通道曲线"
          className="flex items-center gap-0.5 rounded px-1.5 py-0.5 text-[10px] transition-colors hover:opacity-80"
          style={{ color: "var(--alba-muted)" }}
        >
          <RotateCcw size={10} />
          重置
        </button>
      </div>

      {/* 交互式 SVG 曲线画布 */}
      <div
        className="relative overflow-hidden rounded-lg border"
        style={{
          borderColor: "var(--alba-border)",
          background: "rgba(0, 0, 0, 0.28)",
        }}
      >
        <svg
          ref={svgRef}
          viewBox={`0 0 ${width} ${height}`}
          data-testid="tone-curve-svg"
          onPointerDown={handleSvgPointerDown}
          onPointerMove={handleSvgPointerMove}
          onPointerUp={handleSvgPointerUp}
          onPointerCancel={handleSvgPointerUp}
          onDoubleClick={handleDoubleClick}
          onContextMenu={(e) => e.preventDefault()}
          className="block h-[160px] w-full cursor-crosshair touch-none select-none"
        >
          {/* 4×4 精密暗房网格 */}
          {[0.25, 0.5, 0.75].map((q) => (
            <React.Fragment key={q}>
              <line
                x1={width * q}
                y1={0}
                x2={width * q}
                y2={height}
                stroke="rgba(255,255,255,0.07)"
                strokeWidth={1}
              />
              <line
                x1={0}
                y1={height * q}
                x2={width}
                y2={height * q}
                stroke="rgba(255,255,255,0.07)"
                strokeWidth={1}
              />
            </React.Fragment>
          ))}

          {/* 线性基准对角线 */}
          <line
            x1={0}
            y1={height}
            x2={width}
            y2={0}
            stroke="rgba(255,255,255,0.14)"
            strokeDasharray="3 3"
            strokeWidth={1}
          />

          {/* 实时通道直方图底影 */}
          <path d={buildHistPath(histBins, width, height)} fill={meta.histFill} />

          {/* 非当前通道的参考细线 */}
          {(["red", "green", "blue"] as ToneCurveChannel[])
            .filter((ch) => ch !== channel)
            .map((ch) => (
              <path
                key={ch}
                d={buildCurvePath(curve[ch], width, height)}
                fill="none"
                stroke={CHANNEL_META[ch].stroke}
                strokeWidth={1}
                strokeOpacity={0.28}
              />
            ))}

          {/* 当前激活通道三次单调 Hermite 曲线 */}
          <path
            d={buildCurvePath(points, width, height)}
            fill="none"
            stroke={meta.stroke}
            strokeWidth={2}
            strokeLinecap="round"
          />

          {/* 可拖拽控制点 */}
          {points.map((pt, idx) => {
            const cx = pt.x * width;
            const cy = (1 - pt.y) * height;
            const selected = selectedIdx === idx;
            return (
              <g
                key={`${idx}-${pt.x.toFixed(3)}`}
                onContextMenu={(e) => handlePointContextMenu(e, idx)}
              >
                <circle
                  cx={cx}
                  cy={cy}
                  r={selected ? 7 : 5}
                  fill={selected ? "var(--alba-accent)" : meta.stroke}
                  fillOpacity={selected ? 0.3 : 0.15}
                />
                <circle
                  cx={cx}
                  cy={cy}
                  r={selected ? 4 : 3.2}
                  fill={selected ? "var(--alba-accent)" : "#18181a"}
                  stroke={meta.stroke}
                  strokeWidth={1.6}
                />
              </g>
            );
          })}
        </svg>
      </div>

      {/* 一键曲线预设 + 坐标读取 */}
      <div className="flex flex-wrap items-center justify-between gap-1">
        <div className="flex items-center gap-1">
          {(Object.keys(TONE_CURVE_PRESETS) as ToneCurvePresetId[]).map((pid) => (
            <button
              key={pid}
              type="button"
              data-testid={`curve-preset-${pid}`}
              onClick={() => applyPreset(pid)}
              className="rounded border px-1.5 py-0.5 text-[10px] transition-colors hover:opacity-90"
              style={{
                background: "var(--alba-surface)",
                borderColor: "var(--alba-border)",
                color: "var(--alba-muted)",
              }}
            >
              {TONE_CURVE_PRESETS[pid].label}
            </button>
          ))}
        </div>
        <span className="font-mono text-[10px] tabular-nums" style={{ color: "var(--alba-subtle)" }}>
          {activePoint
            ? `入 ${Math.round(activePoint.x * 255)} · 出 ${Math.round(activePoint.y * 255)}`
            : "点击增点 · 右键删点"}
        </span>
      </div>
    </div>
  );
};
