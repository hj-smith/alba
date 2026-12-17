import React from "react";
import { Bandage, Copy, Eraser, Trash2 } from "lucide-react";
import type { SpotHealMode, SpotHealPoint } from "../types/alba";
import { DevelopSlider } from "./DevelopSlider";

interface SpotHealPanelProps {
  spots: SpotHealPoint[];
  selectedSpotId: string | null;
  brushMode: SpotHealMode;
  brushRadius: number; // 0.005 .. 0.15
  brushFeather: number; // 0 .. 100
  brushOpacity: number; // 0 .. 100
  onBrushModeChange: (m: SpotHealMode) => void;
  onBrushRadiusChange: (r: number) => void;
  onBrushFeatherChange: (f: number) => void;
  onBrushOpacityChange: (o: number) => void;
  onSelectSpot: (id: string | null) => void;
  onChangeSpots: (next: SpotHealPoint[]) => void;
}

export const SpotHealPanel: React.FC<SpotHealPanelProps> = ({
  spots,
  selectedSpotId,
  brushMode,
  brushRadius,
  brushFeather,
  brushOpacity,
  onBrushModeChange,
  onBrushRadiusChange,
  onBrushFeatherChange,
  onBrushOpacityChange,
  onSelectSpot,
  onChangeSpots,
}) => {
  const selected = spots.find((s) => s.id === selectedSpotId) ?? null;

  const patchSelected = (patch: Partial<SpotHealPoint>) => {
    if (!selected) return;
    onChangeSpots(spots.map((s) => (s.id === selected.id ? { ...s, ...patch } : s)));
  };

  const deleteSpot = (id: string) => {
    const rest = spots.filter((s) => s.id !== id);
    onChangeSpots(rest);
    if (selectedSpotId === id) onSelectSpot(rest[0]?.id ?? null);
  };

  const activeMode = selected ? selected.mode : brushMode;
  const activeRadiusPct = Math.round((selected ? selected.radius : brushRadius) * 1000) / 10;
  const activeFeather = selected ? selected.feather : brushFeather;
  const activeOpacity = selected ? selected.opacity : brushOpacity;

  return (
    <div className="space-y-3" data-testid="spot-heal-panel">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-1.5 text-[11px] font-semibold">
          <Eraser size={13} style={{ color: "var(--alba-accent)" }} />
          <span>污点消除与修复 (Q · {spots.length} 点)</span>
        </div>
        {spots.length > 0 && (
          <button
            type="button"
            data-testid="spot-clear-all"
            onClick={() => {
              onChangeSpots([]);
              onSelectSpot(null);
            }}
            className="text-[10px] hover:opacity-80"
            style={{ color: "var(--alba-danger)" }}
          >
            清空全部
          </button>
        )}
      </div>

      {spots.length > 16 && (
        <div
          data-testid="spot-budget-notice"
          className="rounded-lg border px-2.5 py-1.5 text-[10px]"
          style={{
            background: "var(--alba-accent-soft)",
            borderColor: "var(--alba-accent)",
            color: "var(--alba-text)",
          }}
        >
          画布预览前 16 个污点，保存与导出完整保留全部 {spots.length} 个
        </div>
      )}

      {/* 修复 vs 仿制 模式切换 */}
      <div className="grid grid-cols-2 gap-1.5">
        <button
          type="button"
          data-testid="spot-mode-heal"
          onClick={() => {
            onBrushModeChange("heal");
            if (selected) patchSelected({ mode: "heal" });
          }}
          className="flex items-center justify-center gap-1.5 rounded-md border py-1.5 text-[11px] font-medium"
          style={{
            background: activeMode === "heal" ? "var(--alba-accent-soft)" : "var(--alba-surface)",
            borderColor: activeMode === "heal" ? "var(--alba-accent)" : "var(--alba-border)",
            color: activeMode === "heal" ? "var(--alba-accent)" : "var(--alba-muted)",
          }}
        >
          <Bandage size={12} />
          内容修复
        </button>
        <button
          type="button"
          data-testid="spot-mode-clone"
          onClick={() => {
            onBrushModeChange("clone");
            if (selected) patchSelected({ mode: "clone" });
          }}
          className="flex items-center justify-center gap-1.5 rounded-md border py-1.5 text-[11px] font-medium"
          style={{
            background: activeMode === "clone" ? "var(--alba-accent-soft)" : "var(--alba-surface)",
            borderColor: activeMode === "clone" ? "var(--alba-accent)" : "var(--alba-border)",
            color: activeMode === "clone" ? "var(--alba-accent)" : "var(--alba-muted)",
          }}
        >
          <Copy size={12} />
          仿制印章
        </button>
      </div>

      {/* 笔刷参数 */}
      <div
        className="rounded-lg border px-2.5 py-2"
        style={{
          background: "var(--alba-surface)",
          borderColor: "var(--alba-border)",
        }}
      >
        <div className="mb-1 text-[10px]" style={{ color: "var(--alba-muted)" }}>
          {selected ? "当前选中消除点参数" : "新建笔刷默认参数 · 直接点击画布放置"}
        </div>
        <DevelopSlider
          label="笔刷大小"
          value={activeRadiusPct}
          min={0.5}
          max={15}
          step={0.1}
          precision={1}
          defaultValue={3.2}
          unit="%"
          onChange={(v) => {
            const norm = v / 100;
            onBrushRadiusChange(norm);
            if (selected) patchSelected({ radius: norm });
          }}
        />
        <DevelopSlider
          label="边缘羽化"
          value={activeFeather}
          min={5}
          max={100}
          defaultValue={45}
          unit="%"
          onChange={(v) => {
            onBrushFeatherChange(v);
            if (selected) patchSelected({ feather: v });
          }}
        />
        <DevelopSlider
          label="不透明度"
          value={activeOpacity}
          min={0}
          max={100}
          defaultValue={100}
          unit="%"
          onChange={(v) => {
            onBrushOpacityChange(v);
            if (selected) patchSelected({ opacity: v });
          }}
        />
      </div>

      {/* 污点列表 */}
      {spots.length === 0 ? (
        <div
          className="rounded-lg border border-dashed p-3 text-center text-[10px]"
          style={{
            borderColor: "var(--alba-border-strong)",
            color: "var(--alba-subtle)",
          }}
        >
          在画布任意污点或杂物处点击即可放置消除圆环；拖动虚线源点可更换采样区域，实时无损修复
        </div>
      ) : (
        <div className="space-y-1">
          {spots.map((sp, idx) => {
            const isSel = sp.id === selectedSpotId;
            return (
              <div
                key={sp.id}
                onClick={() => onSelectSpot(sp.id)}
                data-testid={`spot-item-${idx}`}
                className="flex cursor-pointer items-center justify-between rounded border px-2 py-1 text-[10px]"
                style={{
                  background: isSel ? "var(--alba-accent-soft)" : "var(--alba-surface)",
                  borderColor: isSel ? "var(--alba-accent)" : "var(--alba-border)",
                }}
              >
                <div className="flex items-center gap-1.5 font-mono tabular-nums">
                  <span style={{ color: "var(--alba-accent)" }}>#{idx + 1}</span>
                  <span>{sp.mode === "heal" ? "修复" : "仿制"}</span>
                  <span style={{ color: "var(--alba-subtle)" }}>
                    ({Math.round(sp.x * 100)}, {Math.round(sp.y * 100)})
                  </span>
                </div>
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    deleteSpot(sp.id);
                  }}
                  title="删除该消除点"
                  style={{ color: "var(--alba-danger)" }}
                >
                  <Trash2 size={11} />
                </button>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
