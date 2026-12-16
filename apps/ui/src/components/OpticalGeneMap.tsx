import React, { useMemo, useRef, useState } from "react";
import { Plus, RotateCcw, Sparkles, Trash2 } from "lucide-react";
import type { DevelopRecipe, PresetGene } from "../types/alba";

interface OpticalGeneMapProps {
  presets: PresetGene[];
  currentRecipe: DevelopRecipe;
  compact?: boolean;
  onPreviewDelta: (delta: Partial<DevelopRecipe> | null, label?: string) => void;
  onApplyPreset: (preset: PresetGene) => void;
  onCreatePreset: (name: string) => void;
  onTrashPreset: (id: string) => void;
  onRestorePreset: (id: string) => void;
}

/**
 * 二维光学基因星图（冷暖色温 × 反差柔硬交互散点）：
 * - 鼠标悬停节点或按住平面任意滑行，主画布 60fps 实时连续预览，移开自动还原
 * - 单击即落盘套用；支持重名新建自定义预设与软删进回收站找回
 */
export const OpticalGeneMap: React.FC<OpticalGeneMapProps> = ({
  presets,
  currentRecipe,
  compact = false,
  onPreviewDelta,
  onApplyPreset,
  onCreatePreset,
  onTrashPreset,
  onRestorePreset,
}) => {
  const activePresets = useMemo(() => presets.filter((p) => !p.trashedAt), [presets]);
  const trashedPresets = useMemo(() => presets.filter((p) => p.trashedAt), [presets]);

  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [draggingPlane, setDraggingPlane] = useState(false);
  const [planeCursor, setPlaneCursor] = useState<{ x: number; y: number } | null>(null);
  const [newName, setNewName] = useState("");
  const [showTrashed, setShowTrashed] = useState(false);
  const [filterKind, setFilterKind] = useState<"all" | "xmp" | "cube" | "custom">("all");
  const svgRef = useRef<SVGSVGElement>(null);

  const visiblePresets = useMemo(
    () =>
      activePresets.filter((p) => (filterKind === "all" ? true : p.sourceKind === filterKind)),
    [activePresets, filterKind],
  );

  // 根据光标坐标在基因空间做反距离加权（IDW）连续插值预览
  const previewAtPlaneCoords = (warmth: number, contrastAxis: number) => {
    if (visiblePresets.length === 0) return;
    let wSum = 0;
    let exp = 0;
    let contrast = 0;
    let highlights = 0;
    let shadows = 0;
    let temp = 0;
    let tint = 0;
    let vib = 0;
    let sat = 0;
    let nearest = visiblePresets[0];
    let minDist = Infinity;

    for (const p of visiblePresets) {
      const d = Math.hypot(p.warmth - warmth, p.contrastAxis - contrastAxis);
      if (d < minDist) {
        minDist = d;
        nearest = p;
      }
      const w = 1 / Math.pow(d + 0.14, 2.2);
      wSum += w;
      exp += (p.delta.exposureEv ?? 0) * w;
      contrast += (p.delta.contrast ?? 0) * w;
      highlights += (p.delta.highlights ?? 0) * w;
      shadows += (p.delta.shadows ?? 0) * w;
      temp += (p.delta.tempOffset ?? 0) * w;
      tint += (p.delta.tintOffset ?? 0) * w;
      vib += (p.delta.vibrance ?? 0) * w;
      sat += (p.delta.saturation ?? 0) * w;
    }

    const blended: Partial<DevelopRecipe> = {
      exposureEv: Number((exp / wSum).toFixed(2)),
      contrast: Math.round(contrast / wSum),
      highlights: Math.round(highlights / wSum),
      shadows: Math.round(shadows / wSum),
      tempOffset: Math.round(temp / wSum),
      tintOffset: Math.round(tint / wSum),
      vibrance: Math.round(vib / wSum),
      saturation: Math.round(sat / wSum),
      lutId: nearest.delta.lutId ?? currentRecipe.lutId,
      lutStrength: Math.round((nearest.delta.lutStrength ?? 0) * Math.max(0.25, 1 - minDist)),
    };
    onPreviewDelta(blended, `星图滑行 · 近 ${nearest.name}`);
  };

  const getCoords = (e: React.PointerEvent<SVGSVGElement>) => {
    const rect = svgRef.current?.getBoundingClientRect();
    if (!rect) return null;
    const nx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const ny = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    return {
      nx,
      ny,
      warmth: nx * 2 - 1,
      contrastAxis: (1 - ny) * 2 - 1,
    };
  };

  const handlePlanePointerDown = (e: React.PointerEvent<SVGSVGElement>) => {
    if ((e.target as HTMLElement).dataset.geneDot) return;
    const c = getCoords(e);
    if (!c) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    setDraggingPlane(true);
    setPlaneCursor({ x: c.nx, y: c.ny });
    previewAtPlaneCoords(c.warmth, c.contrastAxis);
  };

  const handlePlanePointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!draggingPlane) return;
    const c = getCoords(e);
    if (!c) return;
    setPlaneCursor({ x: c.nx, y: c.ny });
    previewAtPlaneCoords(c.warmth, c.contrastAxis);
  };

  const handlePlanePointerUp = () => {
    if (!draggingPlane) return;
    setDraggingPlane(false);
    setPlaneCursor(null);
    onPreviewDelta(null);
  };

  const handleCreate = (e: React.FormEvent) => {
    e.preventDefault();
    const label = newName.trim() || "未命名风格配方";
    onCreatePreset(label);
    setNewName("");
  };

  const hoveredPreset = visiblePresets.find((p) => p.id === hoveredId);
  const mapHeight = compact ? 184 : 280;

  return (
    <div className="flex flex-col gap-2.5">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          <Sparkles size={13} style={{ color: "var(--alba-accent)" }} />
          <span className="font-semibold" style={{ color: "var(--alba-text)" }}>
            二维光学基因星图
          </span>
          <span className="text-[10px]" style={{ color: "var(--alba-subtle)" }}>
            ({activePresets.length} 条)
          </span>
        </div>
        <div className="flex items-center gap-1 text-[10px]">
          {(["all", "xmp", "cube", "custom"] as const).map((k) => (
            <button
              key={k}
              type="button"
              onClick={() => setFilterKind(k)}
              className="rounded px-1.5 py-0.5 uppercase transition-colors"
              style={{
                background: filterKind === k ? "var(--alba-accent-soft)" : "transparent",
                color: filterKind === k ? "var(--alba-accent)" : "var(--alba-muted)",
              }}
            >
              {k === "all" ? "全部" : k}
            </button>
          ))}
        </div>
      </div>

      {/* 交互散点星图 */}
      <div
        className="relative overflow-hidden rounded-lg border"
        style={{
          background: "var(--alba-surface)",
          borderColor: "var(--alba-border)",
        }}
      >
        <svg
          ref={svgRef}
          viewBox="0 0 280 200"
          style={{ height: mapHeight }}
          className="block w-full cursor-crosshair touch-none"
          onPointerDown={handlePlanePointerDown}
          onPointerMove={handlePlanePointerMove}
          onPointerUp={handlePlanePointerUp}
          onPointerLeave={() => {
            if (!draggingPlane) {
              setHoveredId(null);
              onPreviewDelta(null);
            }
          }}
        >
          {/* 象限轴线 */}
          <line
            x1={140}
            y1={14}
            x2={140}
            y2={186}
            stroke="var(--alba-border-strong)"
            strokeDasharray="3 3"
          />
          <line
            x1={14}
            y1={100}
            x2={266}
            y2={100}
            stroke="var(--alba-border-strong)"
            strokeDasharray="3 3"
          />

          {/* 四向光学坐标标签 */}
          <text x={140} y={12} textAnchor="middle" fill="var(--alba-subtle)" fontSize="9">
            硬朗 · 高反差
          </text>
          <text x={140} y={196} textAnchor="middle" fill="var(--alba-subtle)" fontSize="9">
            柔和 · 空气感
          </text>
          <text x={8} y={96} textAnchor="start" fill="#6b9ed4" fontSize="9">
            冷青
          </text>
          <text x={272} y={96} textAnchor="end" fill="var(--alba-accent)" fontSize="9">
            暖金
          </text>

          {/* 按住连续探索光标 */}
          {planeCursor && (
            <circle
              cx={planeCursor.x * 280}
              cy={planeCursor.y * 200}
              r={10}
              fill="var(--alba-accent-soft)"
              stroke="var(--alba-accent)"
              strokeWidth={1.2}
            />
          )}

          {/* 基因星点 */}
          {visiblePresets.map((p) => {
            const cx = 22 + ((p.warmth + 1) / 2) * 236;
            const cy = 180 - ((p.contrastAxis + 1) / 2) * 160;
            const isHovered = hoveredId === p.id;
            const fill =
              p.sourceKind === "cube"
                ? "var(--alba-accent)"
                : p.sourceKind === "custom"
                  ? "var(--alba-ok)"
                  : "#8ea8c3";
            return (
              <g
                key={p.id}
                data-gene-dot="true"
                className="cursor-pointer"
                onMouseEnter={() => {
                  setHoveredId(p.id);
                  onPreviewDelta(p.delta, p.name);
                }}
                onMouseLeave={() => {
                  setHoveredId(null);
                  onPreviewDelta(null);
                }}
                onClick={(ev) => {
                  ev.stopPropagation();
                  onApplyPreset(p);
                }}
              >
                <circle
                  data-gene-dot="true"
                  cx={cx}
                  cy={cy}
                  r={isHovered ? 7.5 : 4.8}
                  fill={fill}
                  opacity={isHovered ? 1 : 0.85}
                  stroke={isHovered ? "var(--alba-text)" : "rgba(0,0,0,0.4)"}
                  strokeWidth={isHovered ? 1.6 : 1}
                />
                {(isHovered || !compact) && (
                  <text
                    x={cx}
                    y={cy - 10}
                    textAnchor="middle"
                    fill="var(--alba-text)"
                    fontSize={isHovered ? "9.5" : "8"}
                    fontWeight={isHovered ? "600" : "400"}
                    className="pointer-events-none"
                  >
                    {p.name.slice(0, 10)}
                  </text>
                )}
              </g>
            );
          })}
        </svg>

        <div
          className="flex items-center justify-between border-t px-2.5 py-1.5 text-[10px]"
          style={{ borderColor: "var(--alba-border)", color: "var(--alba-muted)" }}
        >
          <span>
            {hoveredPreset
              ? `悬停直览：${hoveredPreset.name} (${hoveredPreset.sourceKind.toUpperCase()})`
              : draggingPlane
                ? "正在连续插值光学基因 · 60fps 实时预览"
                : "悬停星点或按住空白处拖动实时预览，单击应用"}
          </span>
          <span className="flex items-center gap-2">
            <span style={{ color: "var(--alba-accent)" }}>● CUBE</span>
            <span style={{ color: "#8ea8c3" }}>● XMP</span>
            <span style={{ color: "var(--alba-ok)" }}>● 自建</span>
          </span>
        </div>
      </div>

      {/* 保存当前参数为自定义预设（允许重名） */}
      <form onSubmit={handleCreate} className="flex items-center gap-1.5">
        <input
          type="text"
          value={newName}
          onChange={(e) => setNewName(e.target.value)}
          placeholder="存当前参数为预设（允许重名）…"
          className="min-w-0 flex-1 rounded border px-2 py-1 text-[11px] outline-none"
          style={{
            background: "var(--alba-surface)",
            borderColor: "var(--alba-border)",
            color: "var(--alba-text)",
          }}
        />
        <button
          type="submit"
          className="flex items-center gap-1 rounded px-2 py-1 text-[11px] font-medium transition-opacity hover:opacity-90"
          style={{
            background: "var(--alba-accent)",
            color: "var(--alba-accent-fg)",
          }}
        >
          <Plus size={12} />
          新建
        </button>
      </form>

      {/* 预设卡片快选 + 回收站切换 */}
      <div className="flex items-center justify-between text-[10px]">
        <span style={{ color: "var(--alba-muted)" }}>
          {showTrashed ? `预设回收站 (${trashedPresets.length})` : "快速预设清单"}
        </span>
        <button
          type="button"
          onClick={() => setShowTrashed((v) => !v)}
          className="hover:underline"
          style={{ color: "var(--alba-accent)" }}
        >
          {showTrashed ? "返回预设列表" : `回收站 (${trashedPresets.length})`}
        </button>
      </div>

      <div className="max-h-40 space-y-1 overflow-y-auto pr-0.5">
        {!showTrashed ? (
          visiblePresets.map((p) => (
            <div
              key={p.id}
              onMouseEnter={() => {
                setHoveredId(p.id);
                onPreviewDelta(p.delta, p.name);
              }}
              onMouseLeave={() => {
                setHoveredId(null);
                onPreviewDelta(null);
              }}
              className="group flex items-center justify-between rounded border px-2 py-1 text-[11px] transition-colors"
              style={{
                background:
                  hoveredId === p.id ? "var(--alba-surface-hover)" : "var(--alba-surface)",
                borderColor:
                  hoveredId === p.id ? "var(--alba-accent)" : "var(--alba-border)",
              }}
            >
              <button
                type="button"
                onClick={() => onApplyPreset(p)}
                className="flex min-w-0 flex-1 items-center gap-1.5 text-left"
              >
                <span className="truncate font-medium" style={{ color: "var(--alba-text)" }}>
                  {p.name}
                </span>
                <span
                  className="shrink-0 rounded px-1 text-[9px] uppercase"
                  style={{
                    background: "var(--alba-panel)",
                    color: "var(--alba-subtle)",
                  }}
                >
                  {p.sourceKind}
                </span>
              </button>
              <button
                type="button"
                onClick={() => onTrashPreset(p.id)}
                title="软删至回收站（可随时恢复）"
                className="opacity-0 transition-opacity group-hover:opacity-100"
                style={{ color: "var(--alba-muted)" }}
              >
                <Trash2 size={12} />
              </button>
            </div>
          ))
        ) : trashedPresets.length === 0 ? (
          <div className="py-3 text-center text-[11px]" style={{ color: "var(--alba-subtle)" }}>
            预设回收站为空
          </div>
        ) : (
          trashedPresets.map((p) => (
            <div
              key={p.id}
              className="flex items-center justify-between rounded border px-2 py-1 text-[11px]"
              style={{
                background: "var(--alba-surface)",
                borderColor: "var(--alba-border)",
              }}
            >
              <span className="truncate" style={{ color: "var(--alba-muted)" }}>
                {p.name}
              </span>
              <button
                type="button"
                onClick={() => onRestorePreset(p.id)}
                className="flex items-center gap-1 text-[10px]"
                style={{ color: "var(--alba-accent)" }}
              >
                <RotateCcw size={11} />
                还原
              </button>
            </div>
          ))
        )}
      </div>
    </div>
  );
};
