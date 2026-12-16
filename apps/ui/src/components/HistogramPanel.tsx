import React from "react";
import type { HistogramStats } from "../types/alba";

interface HistogramPanelProps {
  stats: HistogramStats;
  showClipping: boolean;
  onToggleClipping: () => void;
}

function buildAreaPath(bins: number[], width: number, height: number): string {
  if (bins.length === 0) return "";
  const step = width / (bins.length - 1);
  let d = `M 0 ${height}`;
  for (let i = 0; i < bins.length; i++) {
    const x = i * step;
    const y = height - bins[i] * (height - 4);
    d += ` L ${x.toFixed(1)} ${y.toFixed(1)}`;
  }
  d += ` L ${width} ${height} Z`;
  return d;
}

export const HistogramPanel: React.FC<HistogramPanelProps> = ({
  stats,
  showClipping,
  onToggleClipping,
}) => {
  const w = 248;
  const h = 68;
  const hasHighClip =
    stats.clipHighR > 0.2 || stats.clipHighG > 0.2 || stats.clipHighB > 0.2;
  const hasLowClip = stats.clipLowPct > 0.5;

  return (
    <div
      className="rounded-lg border p-2.5"
      style={{
        background: "var(--alba-surface)",
        borderColor: "var(--alba-border)",
      }}
    >
      <div className="mb-1.5 flex items-center justify-between text-[10px]">
        <span style={{ color: "var(--alba-muted)" }}>实时直方图 · Linear → sRGB</span>
        <button
          type="button"
          onClick={onToggleClipping}
          title="切换画布高光/暗部溢出警示叠层 (J)"
          className="rounded px-1.5 py-0.5 text-[10px] font-medium transition-colors"
          style={{
            background: showClipping ? "var(--alba-accent-soft)" : "transparent",
            color: showClipping ? "var(--alba-accent)" : "var(--alba-subtle)",
            border: `1px solid ${showClipping ? "var(--alba-accent)" : "var(--alba-border)"}`,
          }}
        >
          {showClipping ? "溢出警示 · 开" : "溢出警示"}
        </button>
      </div>

      <svg
        viewBox={`0 0 ${w} ${h}`}
        className="h-[68px] w-full overflow-hidden rounded"
        style={{ background: "rgba(0, 0, 0, 0.22)" }}
      >
        {/* 25% / 50% / 75% 光学灰刻度线 */}
        {[0.25, 0.5, 0.75].map((q) => (
          <line
            key={q}
            x1={w * q}
            y1={0}
            x2={w * q}
            y2={h}
            stroke="rgba(255,255,255,0.06)"
            strokeWidth={1}
          />
        ))}
        <path d={buildAreaPath(stats.binsR, w, h)} fill="rgba(224, 90, 90, 0.34)" />
        <path d={buildAreaPath(stats.binsG, w, h)} fill="rgba(90, 196, 120, 0.34)" />
        <path d={buildAreaPath(stats.binsB, w, h)} fill="rgba(90, 156, 224, 0.34)" />
      </svg>

      {/* 分通道高光溢出 & 死黑指示 */}
      <div className="mt-1.5 flex items-center justify-between text-[10px] tabular-nums">
        <div className="flex items-center gap-1.5">
          <span style={{ color: hasLowClip ? "var(--alba-info)" : "var(--alba-subtle)" }}>
            暗部 {stats.clipLowPct.toFixed(1)}%
          </span>
        </div>
        <div className="flex items-center gap-2 font-mono">
          <span
            style={{
              color: stats.clipHighR > 0.2 ? "#e05a5a" : "var(--alba-subtle)",
              fontWeight: stats.clipHighR > 0.2 ? 600 : 400,
            }}
          >
            R {stats.clipHighR.toFixed(1)}%
          </span>
          <span
            style={{
              color: stats.clipHighG > 0.2 ? "#5ac478" : "var(--alba-subtle)",
              fontWeight: stats.clipHighG > 0.2 ? 600 : 400,
            }}
          >
            G {stats.clipHighG.toFixed(1)}%
          </span>
          <span
            style={{
              color: stats.clipHighB > 0.2 ? "#5a9ce0" : "var(--alba-subtle)",
              fontWeight: stats.clipHighB > 0.2 ? 600 : 400,
            }}
          >
            B {stats.clipHighB.toFixed(1)}%
          </span>
          {hasHighClip && (
            <span
              className="h-1.5 w-1.5 rounded-full"
              style={{ background: "var(--alba-danger)" }}
              title="存在通道高光溢出"
            />
          )}
        </div>
      </div>
    </div>
  );
};
