import React, { useRef } from "react";
import { Check, Crop, FlipHorizontal, FlipVertical, RotateCcw } from "lucide-react";
import { fitCropToAspect, getPresetAspectValue } from "../lib/geometryMath";
import {
  DEFAULT_GEOMETRY,
  type CropAspectPreset,
  type GeometryConfig,
} from "../types/alba";
import { DevelopSlider } from "./DevelopSlider";

interface CropTransformPanelProps {
  geometry: GeometryConfig;
  imageAspect: number;
  cropMode: boolean;
  onToggleCropMode: (active: boolean) => void;
  onChange: (next: GeometryConfig) => void;
}

const ASPECT_PRESETS: Array<{ id: CropAspectPreset; label: string }> = [
  { id: "free", label: "自由" },
  { id: "original", label: "原比例" },
  { id: "3:2", label: "3:2" },
  { id: "16:9", label: "16:9" },
  { id: "4:5", label: "4:5" },
  { id: "1:1", label: "1:1" },
  { id: "2.39:1", label: "2.39:1" },
];

export const CropTransformPanel: React.FC<CropTransformPanelProps> = ({
  geometry,
  imageAspect,
  cropMode,
  onToggleCropMode,
  onChange,
}) => {
  const dialRef = useRef<HTMLDivElement>(null);
  const dialDragRef = useRef<{ startX: number; startAngle: number } | null>(null);

  const handleSelectAspect = (preset: CropAspectPreset) => {
    const targetAspect = getPresetAspectValue(preset, imageAspect);
    const nextCrop =
      preset === "free" ? geometry.crop : fitCropToAspect(targetAspect, imageAspect);
    onChange({
      ...geometry,
      aspectRatio: preset,
      crop: nextCrop,
    });
  };

  const handleDialDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    dialDragRef.current = {
      startX: e.clientX,
      startAngle: geometry.straightenDeg,
    };
  };

  const handleDialMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const drag = dialDragRef.current;
    if (!drag) return;
    const dx = e.clientX - drag.startX;
    const factor = e.shiftKey ? 0.05 : 0.25;
    const next = Math.max(-45, Math.min(45, drag.startAngle + dx * factor));
    onChange({
      ...geometry,
      straightenDeg: Number(next.toFixed(1)),
    });
  };

  const handleDialUp = () => {
    dialDragRef.current = null;
  };

  const ticks: number[] = [];
  for (let a = -45; a <= 45; a += 5) ticks.push(a);

  return (
    <div className="space-y-3" data-testid="crop-transform-panel">
      {/* 顶部标题 + 裁切完成按钮 */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-1.5 text-[11px] font-semibold">
          <Crop size={13} style={{ color: "var(--alba-accent)" }} />
          <span>裁切与校正 (R)</span>
        </div>
        <button
          type="button"
          data-testid="crop-done-btn"
          onClick={() => onToggleCropMode(!cropMode)}
          className="flex items-center gap-1 rounded px-2 py-0.5 text-[10px] font-medium"
          style={{
            background: cropMode ? "var(--alba-accent)" : "var(--alba-surface)",
            color: cropMode ? "var(--alba-accent-fg)" : "var(--alba-text)",
            border: "1px solid var(--alba-border)",
          }}
        >
          <Check size={10} />
          {cropMode ? "完成裁切" : "进入裁切"}
        </button>
      </div>

      {/* 比例锁定预设 */}
      <div>
        <div className="mb-1.5 flex items-center justify-between text-[10px]">
          <span style={{ color: "var(--alba-muted)" }}>构图画幅比例</span>
          <span className="font-mono tabular-nums" style={{ color: "var(--alba-subtle)" }}>
            {Math.round(geometry.crop.w * 100)}% × {Math.round(geometry.crop.h * 100)}%
          </span>
        </div>
        <div className="grid grid-cols-4 gap-1">
          {ASPECT_PRESETS.map((item) => {
            const active = geometry.aspectRatio === item.id;
            return (
              <button
                key={item.id}
                type="button"
                data-testid={`crop-aspect-${item.id}`}
                onClick={() => handleSelectAspect(item.id)}
                className="rounded border py-1 text-[10px] font-medium transition-colors"
                style={{
                  background: active ? "var(--alba-accent-soft)" : "var(--alba-surface)",
                  borderColor: active ? "var(--alba-accent)" : "var(--alba-border)",
                  color: active ? "var(--alba-accent)" : "var(--alba-muted)",
                }}
              >
                {item.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* 交互式水平拉直角度转盘 (-45° .. +45°) */}
      <div
        className="rounded-lg border p-2.5"
        style={{
          background: "var(--alba-surface)",
          borderColor: "var(--alba-border)",
        }}
      >
        <div className="mb-1.5 flex items-center justify-between text-[10px]">
          <span style={{ color: "var(--alba-muted)" }}>水平拉直角度转盘</span>
          <button
            type="button"
            onDoubleClick={() => onChange({ ...geometry, straightenDeg: 0 })}
            onClick={() => onChange({ ...geometry, straightenDeg: 0 })}
            title="点击归零拉直角度"
            className="font-mono font-medium tabular-nums"
            style={{
              color:
                Math.abs(geometry.straightenDeg) > 0.05
                  ? "var(--alba-accent)"
                  : "var(--alba-subtle)",
            }}
          >
            {geometry.straightenDeg > 0 ? "+" : ""}
            {geometry.straightenDeg.toFixed(1)}°
          </button>
        </div>

        <div
          ref={dialRef}
          data-testid="straighten-dial"
          onPointerDown={handleDialDown}
          onPointerMove={handleDialMove}
          onPointerUp={handleDialUp}
          onPointerCancel={handleDialUp}
          onDoubleClick={() => onChange({ ...geometry, straightenDeg: 0 })}
          title="左右拖动拉直水平线 · Shift 精密微调 · 双击归零"
          className="relative h-9 cursor-ew-resize overflow-hidden rounded border touch-none select-none"
          style={{
            background: "rgba(0,0,0,0.22)",
            borderColor: "var(--alba-border)",
          }}
        >
          {/* 滚动刻度条 */}
          <div
            className="absolute inset-y-0 flex items-end justify-center"
            style={{
              left: "50%",
              transform: `translateX(${-geometry.straightenDeg * 5}px)`,
            }}
          >
            {ticks.map((deg) => {
              const major = deg % 15 === 0;
              return (
                <div
                  key={deg}
                  className="absolute bottom-1 flex flex-col items-center"
                  style={{ left: `${deg * 5}px`, transform: "translateX(-50%)" }}
                >
                  {major && (
                    <span
                      className="mb-0.5 font-mono text-[8px]"
                      style={{ color: "var(--alba-subtle)" }}
                    >
                      {deg}
                    </span>
                  )}
                  <div
                    style={{
                      width: 1,
                      height: major ? 12 : 7,
                      background: deg === 0 ? "var(--alba-accent)" : "var(--alba-muted)",
                      opacity: major ? 0.9 : 0.45,
                    }}
                  />
                </div>
              );
            })}
          </div>

          {/* 中央晨曦指针 */}
          <div
            className="pointer-events-none absolute top-0 bottom-0 left-1/2 w-[1.5px] -translate-x-1/2"
            style={{ background: "var(--alba-accent)" }}
          />
        </div>

        <DevelopSlider
          label="精调角度"
          value={geometry.straightenDeg}
          min={-45}
          max={45}
          step={0.1}
          precision={1}
          unit="°"
          onChange={(v) => onChange({ ...geometry, straightenDeg: v })}
        />
      </div>

      {/* 3×3 透视梯形校正 */}
      <div
        className="rounded-lg border px-2.5 py-2"
        style={{
          background: "var(--alba-surface)",
          borderColor: "var(--alba-border)",
        }}
      >
        <div className="mb-1 text-[10px] font-medium" style={{ color: "var(--alba-muted)" }}>
          透视梯形校正
        </div>
        <DevelopSlider
          label="垂直透视"
          value={geometry.perspectiveV}
          min={-100}
          max={100}
          step={1}
          onChange={(v) => onChange({ ...geometry, perspectiveV: v })}
        />
        <DevelopSlider
          label="水平透视"
          value={geometry.perspectiveH}
          min={-100}
          max={100}
          step={1}
          onChange={(v) => onChange({ ...geometry, perspectiveH: v })}
        />
      </div>

      {/* 镜像翻转与重置 */}
      <div className="flex items-center gap-1.5">
        <button
          type="button"
          data-testid="crop-flip-h"
          onClick={() => onChange({ ...geometry, flipH: !geometry.flipH })}
          className="flex flex-1 items-center justify-center gap-1 rounded border py-1.5 text-[10px] font-medium"
          style={{
            background: geometry.flipH ? "var(--alba-accent-soft)" : "var(--alba-surface)",
            borderColor: geometry.flipH ? "var(--alba-accent)" : "var(--alba-border)",
            color: geometry.flipH ? "var(--alba-accent)" : "var(--alba-text)",
          }}
        >
          <FlipHorizontal size={11} />
          水平翻转
        </button>
        <button
          type="button"
          data-testid="crop-flip-v"
          onClick={() => onChange({ ...geometry, flipV: !geometry.flipV })}
          className="flex flex-1 items-center justify-center gap-1 rounded border py-1.5 text-[10px] font-medium"
          style={{
            background: geometry.flipV ? "var(--alba-accent-soft)" : "var(--alba-surface)",
            borderColor: geometry.flipV ? "var(--alba-accent)" : "var(--alba-border)",
            color: geometry.flipV ? "var(--alba-accent)" : "var(--alba-text)",
          }}
        >
          <FlipVertical size={11} />
          垂直翻转
        </button>
        <button
          type="button"
          data-testid="crop-reset-btn"
          onClick={() =>
            onChange({
              ...DEFAULT_GEOMETRY,
              crop: { ...DEFAULT_GEOMETRY.crop },
            })
          }
          title="重置全部裁切与透视"
          className="flex items-center gap-1 rounded border px-2 py-1.5 text-[10px]"
          style={{
            background: "var(--alba-surface)",
            borderColor: "var(--alba-border)",
            color: "var(--alba-muted)",
          }}
        >
          <RotateCcw size={11} />
          重置
        </button>
      </div>
    </div>
  );
};
