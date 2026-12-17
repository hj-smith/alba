import React, { useRef, useState } from "react";
import { RotateCcw } from "lucide-react";
import {
  DEFAULT_COLOR_GRADING,
  DEFAULT_COLOR_WHEEL,
  type ColorGradingConfig,
  type ColorWheelValue,
} from "../types/alba";
import { DevelopSlider } from "./DevelopSlider";

interface ColorGradingWheelsProps {
  grading: ColorGradingConfig;
  onChange: (next: ColorGradingConfig) => void;
}

type WheelSlot = "shadows" | "midtones" | "highlights" | "global";

const WHEEL_LABELS: Record<WheelSlot, string> = {
  shadows: "阴影",
  midtones: "中间调",
  highlights: "高光",
  global: "全局",
};

interface SingleWheelProps {
  slot: WheelSlot;
  title: string;
  value: ColorWheelValue;
  size: number;
  onChange: (next: ColorWheelValue) => void;
}

const SingleColorWheel: React.FC<SingleWheelProps> = ({
  slot,
  title,
  value,
  size,
  onChange,
}) => {
  const wheelRef = useRef<HTMLDivElement>(null);
  const draggingRef = useRef(false);

  const updateFromClient = (clientX: number, clientY: number) => {
    const rect = wheelRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return;
    const cx = rect.left + rect.width * 0.5;
    const cy = rect.top + rect.height * 0.5;
    const radius = rect.width * 0.44;
    const dx = clientX - cx;
    const dy = clientY - cy;
    const dist = Math.hypot(dx, dy);
    const sat = Math.round(Math.max(0, Math.min(100, (dist / radius) * 100)));
    // 数学坐标系角度映射到 OkLab 色相（与 WGSL cos(hue), sin(hue) 对齐，注意屏幕 y 向下）
    let deg = (Math.atan2(-dy, dx) * 180) / Math.PI;
    if (deg < 0) deg += 360;
    onChange({
      ...value,
      hue: Math.round(deg) % 360,
      sat,
    });
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    draggingRef.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
    updateFromClient(e.clientX, e.clientY);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current) return;
    updateFromClient(e.clientX, e.clientY);
  };

  const handlePointerUp = () => {
    draggingRef.current = false;
  };

  const rad = (value.hue * Math.PI) / 180;
  const rFrac = (value.sat / 100) * 0.44;
  const dotX = 50 + Math.cos(rad) * rFrac * 100;
  const dotY = 50 - Math.sin(rad) * rFrac * 100;

  return (
    <div className="flex flex-col items-center gap-1">
      <div className="flex w-full items-center justify-between text-[10px]">
        <span className="font-medium" style={{ color: "var(--alba-text)" }}>
          {title}
        </span>
        <span className="font-mono text-[9px] tabular-nums" style={{ color: "var(--alba-subtle)" }}>
          {value.sat > 0 ? `${value.hue}°·${value.sat}` : "中性"}
        </span>
      </div>

      {/* 交互圆形色轮盘 */}
      <div
        ref={wheelRef}
        data-testid={`grading-wheel-${slot}`}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        onDoubleClick={() => onChange({ ...DEFAULT_COLOR_WHEEL })}
        title="拖动调节色相与色度 · 双击归零"
        className="relative cursor-crosshair rounded-full border touch-none select-none"
        style={{
          width: size,
          height: size,
          borderColor: "var(--alba-border-strong)",
          background:
            "radial-gradient(circle, rgba(36,36,40,0.92) 0%, rgba(36,36,40,0.45) 45%, rgba(36,36,40,0.08) 100%), conic-gradient(from 90deg, #ff5e5b, #ff9d47, #f5e24e, #5ad469, #3fd0d4, #5588f2, #9b64f0, #f059b4, #ff5e5b)",
        }}
      >
        {/* 十字准星 */}
        <div
          className="pointer-events-none absolute top-1/2 left-2 right-2 h-[1px] -translate-y-1/2"
          style={{ background: "rgba(255,255,255,0.16)" }}
        />
        <div
          className="pointer-events-none absolute top-2 bottom-2 left-1/2 w-[1px] -translate-x-1/2"
          style={{ background: "rgba(255,255,255,0.16)" }}
        />

        {/* 圆心连线 SVG */}
        <svg className="pointer-events-none absolute inset-0 h-full w-full" viewBox="0 0 100 100">
          <line
            x1={50}
            y1={50}
            x2={dotX}
            y2={dotY}
            stroke="rgba(255,255,255,0.65)"
            strokeWidth={1.4}
          />
        </svg>

        {/* 拖拽圆点 */}
        <div
          className="pointer-events-none absolute h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white shadow"
          style={{
            left: `${dotX}%`,
            top: `${dotY}%`,
            background:
              value.sat > 0 ? `hsl(${value.hue}, 82%, 58%)` : "rgba(236, 236, 239, 0.85)",
          }}
        />
      </div>

      {/* 单轮专属明度微调 */}
      <div className="w-full">
        <DevelopSlider
          label="明度"
          value={value.lum}
          min={-100}
          max={100}
          step={1}
          onChange={(v) => onChange({ ...value, lum: v })}
        />
      </div>
    </div>
  );
};

export const ColorGradingWheels: React.FC<ColorGradingWheelsProps> = ({
  grading,
  onChange,
}) => {
  const [view, setView] = useState<"tri" | WheelSlot>("tri");

  const updateSlot = (slot: WheelSlot, val: ColorWheelValue) => {
    onChange({ ...grading, [slot]: val });
  };

  const resetAll = () => {
    onChange({
      shadows: { ...DEFAULT_COLOR_GRADING.shadows },
      midtones: { ...DEFAULT_COLOR_GRADING.midtones },
      highlights: { ...DEFAULT_COLOR_GRADING.highlights },
      global: { ...DEFAULT_COLOR_GRADING.global },
      balance: 0,
      blending: 50,
    });
  };

  return (
    <div className="space-y-2.5" data-testid="color-grading-panel">
      {/* 模式切换：三轮并览 / 单轮大盘 */}
      <div className="flex items-center justify-between gap-1">
        <div
          className="flex items-center gap-0.5 rounded-md p-0.5 text-[10px]"
          style={{ background: "var(--alba-surface)" }}
        >
          <button
            type="button"
            onClick={() => setView("tri")}
            className="rounded px-1.5 py-0.5 font-medium"
            style={{
              background: view === "tri" ? "var(--alba-accent-soft)" : "transparent",
              color: view === "tri" ? "var(--alba-accent)" : "var(--alba-muted)",
            }}
          >
            三轮
          </button>
          {(["shadows", "midtones", "highlights", "global"] as WheelSlot[]).map((slot) => (
            <button
              key={slot}
              type="button"
              data-testid={`grading-tab-${slot}`}
              onClick={() => setView(slot)}
              className="rounded px-1.5 py-0.5 font-medium"
              style={{
                background: view === slot ? "var(--alba-accent-soft)" : "transparent",
                color: view === slot ? "var(--alba-accent)" : "var(--alba-muted)",
              }}
            >
              {WHEEL_LABELS[slot]}
            </button>
          ))}
        </div>

        <button
          type="button"
          onClick={resetAll}
          title="归零全部色轮"
          className="flex items-center gap-0.5 text-[10px] hover:opacity-80"
          style={{ color: "var(--alba-muted)" }}
        >
          <RotateCcw size={10} />
          归零
        </button>
      </div>

      {/* 色轮主体 */}
      {view === "tri" ? (
        <div className="grid grid-cols-3 gap-2">
          <SingleColorWheel
            slot="shadows"
            title="阴影"
            value={grading.shadows}
            size={74}
            onChange={(v) => updateSlot("shadows", v)}
          />
          <SingleColorWheel
            slot="midtones"
            title="中间调"
            value={grading.midtones}
            size={74}
            onChange={(v) => updateSlot("midtones", v)}
          />
          <SingleColorWheel
            slot="highlights"
            title="高光"
            value={grading.highlights}
            size={74}
            onChange={(v) => updateSlot("highlights", v)}
          />
        </div>
      ) : (
        <div className="flex justify-center py-1">
          <div className="w-[176px]">
            <SingleColorWheel
              slot={view}
              title={WHEEL_LABELS[view]}
              value={grading[view]}
              size={146}
              onChange={(v) => updateSlot(view, v)}
            />
          </div>
        </div>
      )}

      {/* 平衡 & 混合 */}
      <div
        className="border-t pt-1.5"
        style={{ borderColor: "var(--alba-border)" }}
      >
        <DevelopSlider
          label="冷暖平衡"
          value={grading.balance}
          min={-100}
          max={100}
          step={1}
          onChange={(v) => onChange({ ...grading, balance: v })}
        />
        <DevelopSlider
          label="过渡柔和度"
          value={grading.blending}
          min={0}
          max={100}
          defaultValue={50}
          step={1}
          unit="%"
          onChange={(v) => onChange({ ...grading, blending: v })}
        />
      </div>
    </div>
  );
};
