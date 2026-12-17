import React, { useCallback, useEffect, useRef, useState } from "react";

interface DevelopSliderProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  defaultValue?: number;
  unit?: string;
  precision?: number;
  trackGradient?: string;
  onChange: (next: number) => void;
  onCommit?: (finalValue: number) => void;
}

/**
 * 苹果级光学暗房阻尼滑块：
 * - 双击标签或滑轨瞬时归零（defaultValue）
 * - 按住 Shift 拖动自动降为 0.1× 精密微调阻尼
 * - 鼠标滚轮悬停微调
 * - 等宽数字 tabular-nums 零抖动
 */
export const DevelopSlider: React.FC<DevelopSliderProps> = ({
  label,
  value,
  min,
  max,
  step = 1,
  defaultValue = 0,
  unit = "",
  precision = 0,
  trackGradient,
  onChange,
  onCommit,
}) => {
  const rootRef = useRef<HTMLDivElement>(null);
  const trackRef = useRef<HTMLDivElement>(null);
  const dragRef = useRef<{
    startX: number;
    startValue: number;
    lastValue: number;
    width: number;
  } | null>(null);
  const [dragging, setDragging] = useState(false);
  const [fineMode, setFineMode] = useState(false);

  const clampAndSnap = useCallback(
    (raw: number, fine: boolean) => {
      const clamped = Math.max(min, Math.min(max, raw));
      const activeStep = fine ? step * 0.1 : step;
      // 零点轻微磁吸（非 fine 模式）
      if (!fine && Math.abs(clamped - defaultValue) < (max - min) * 0.012) {
        return defaultValue;
      }
      const snapped = Math.round(clamped / activeStep) * activeStep;
      return Number(snapped.toFixed(Math.max(precision + (fine ? 1 : 0), 2)));
    },
    [defaultValue, max, min, precision, step],
  );

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    const rect = trackRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return;

    e.currentTarget.setPointerCapture(e.pointerId);
    const fine = e.shiftKey;
    setDragging(true);
    setFineMode(fine);

    // 若未按 Shift，直接跳到点击位置；按住 Shift 时从当前值精密相对拖移
    let baseValue = value;
    if (!fine) {
      const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      baseValue = clampAndSnap(min + ratio * (max - min), false);
      onChange(baseValue);
    }

    dragRef.current = {
      startX: e.clientX,
      startValue: baseValue,
      lastValue: baseValue,
      width: rect.width,
    };
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const state = dragRef.current;
    if (!state) return;
    const fine = e.shiftKey;
    setFineMode(fine);
    const dx = e.clientX - state.startX;
    const factor = fine ? 0.1 : 1.0;
    const delta = (dx / state.width) * (max - min) * factor;
    const nextVal = clampAndSnap(state.startValue + delta, fine);
    state.lastValue = nextVal;
    onChange(nextVal);
  };

  const handlePointerUp = () => {
    const state = dragRef.current;
    dragRef.current = null;
    setDragging(false);
    setFineMode(false);
    if (state) {
      onCommit?.(state.lastValue);
    }
  };

  const wheelStateRef = useRef({ value, step, clampAndSnap, onChange, onCommit });
  wheelStateRef.current = { value, step, clampAndSnap, onChange, onCommit };

  useEffect(() => {
    const el = rootRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const { value: cur, step: st, clampAndSnap: snap, onChange: change, onCommit: commit } =
        wheelStateRef.current;
      const dir = e.deltaY < 0 ? 1 : -1;
      const fine = e.shiftKey;
      const next = snap(cur + dir * st * (fine ? 0.1 : 1), fine);
      change(next);
      commit?.(next);
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, []);

  const reset = () => {
    onChange(defaultValue);
    onCommit?.(defaultValue);
  };

  const pct = ((value - min) / (max - min)) * 100;
  const zeroPct = ((defaultValue - min) / (max - min)) * 100;
  const fillLeft = Math.min(pct, zeroPct);
  const fillWidth = Math.abs(pct - zeroPct);
  const isModified = Math.abs(value - defaultValue) > 1e-4;

  const formatted = `${value > 0 && min < 0 ? "+" : ""}${value.toFixed(
    fineMode ? Math.max(precision, 1) : precision,
  )}${unit}`;

  return (
    <div ref={rootRef} className="group py-1.5">
      <div className="mb-1 flex items-center justify-between text-[11px]">
        <button
          type="button"
          onDoubleClick={reset}
          title="双击重置 · 按住 Shift 拖动精细微调"
          className="flex items-center gap-1.5 text-left font-medium transition-colors"
          style={{ color: isModified ? "var(--alba-text)" : "var(--alba-muted)" }}
        >
          <span>{label}</span>
          {fineMode && (
            <span
              className="rounded px-1 py-0 text-[9px] font-semibold"
              style={{
                background: "var(--alba-accent-soft)",
                color: "var(--alba-accent)",
              }}
            >
              0.1×
            </span>
          )}
        </button>
        <button
          type="button"
          onDoubleClick={reset}
          title="双击归零"
          className="tabular-nums font-mono text-[11px] transition-colors"
          style={{ color: isModified ? "var(--alba-accent)" : "var(--alba-subtle)" }}
        >
          {formatted}
        </button>
      </div>

      <div
        ref={trackRef}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        onDoubleClick={reset}
        className="relative flex h-4 cursor-ew-resize items-center touch-none"
      >
        {/* 轨道底槽 */}
        <div
          className="relative h-[3px] w-full rounded-full"
          style={{
            background: trackGradient ?? "var(--alba-border-strong)",
          }}
        >
          {/* 零点刻度 */}
          {min < defaultValue && max > defaultValue && (
            <div
              className="absolute top-[-2px] h-[7px] w-[1px]"
              style={{
                left: `${zeroPct}%`,
                background: "var(--alba-subtle)",
              }}
            />
          )}

          {/* 激活填充条 */}
          {!trackGradient && (
            <div
              className="absolute top-0 h-full rounded-full"
              style={{
                left: `${fillLeft}%`,
                width: `${fillWidth}%`,
                background: "var(--alba-accent)",
                opacity: dragging ? 1 : 0.82,
              }}
            />
          )}
        </div>

        {/* 晨曦游标圆点 */}
        <div
          className="pointer-events-none absolute top-1/2 -translate-x-1/2 -translate-y-1/2 rounded-full transition-transform duration-75"
          style={{
            left: `${pct}%`,
            width: dragging ? 12 : 10,
            height: dragging ? 12 : 10,
            background: isModified || dragging ? "var(--alba-accent)" : "var(--alba-text)",
            boxShadow: dragging ? "0 0 0 3px var(--alba-accent-soft)" : "0 1px 3px rgba(0,0,0,0.45)",
          }}
        />
      </div>
    </div>
  );
};
