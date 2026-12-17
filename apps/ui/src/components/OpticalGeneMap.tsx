import React, { useEffect, useMemo, useRef, useState } from "react";
import { FolderOpen, Plus, RotateCcw, Sparkles, Trash2 } from "lucide-react";
import { albaBridge } from "../lib/tauriBridge";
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
  onImportPresetsFolder?: () => void;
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
  onImportPresetsFolder,
}) => {
  const activePresets = useMemo(
    () =>
      presets.filter(
        (p) => !p.trashedAt && !p.indexedOnly && Object.keys(p.delta ?? {}).length > 0,
      ),
    [presets],
  );
  const trashedPresets = useMemo(() => presets.filter((p) => p.trashedAt), [presets]);

  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [draggingPlane, setDraggingPlane] = useState(false);
  const [planeCursor, setPlaneCursor] = useState<{ x: number; y: number } | null>(null);
  const [newName, setNewName] = useState("");
  const [showTrashed, setShowTrashed] = useState(false);
  const [filterKind, setFilterKind] = useState<"all" | "xmp" | "cube" | "custom">("all");
  const svgRef = useRef<SVGSVGElement>(null);

  const onPreviewDeltaRef = useRef(onPreviewDelta);
  onPreviewDeltaRef.current = onPreviewDelta;

  useEffect(() => {
    return () => {
      onPreviewDeltaRef.current(null);
    };
  }, []);

  useEffect(() => {
    setHoveredId(null);
    setDraggingPlane(false);
    setPlaneCursor(null);
    onPreviewDeltaRef.current(null);
  }, [filterKind, showTrashed]);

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
    onPreviewDelta(blended, `风格探索 · 接近 ${nearest.name}`);
  };

  const getCoords = (e: React.PointerEvent<SVGSVGElement>) => {
    const rect = svgRef.current?.getBoundingClientRect();
    if (!rect) return null;
    const nx = Math.max(0.11, Math.min(0.89, (e.clientX - rect.left) / rect.width));
    const ny = Math.max(0.16, Math.min(0.84, (e.clientY - rect.top) / rect.height));
    const warmth = Math.max(-1, Math.min(1, ((nx - 0.11) / 0.78) * 2 - 1));
    const contrastAxis = Math.max(-1, Math.min(1, (1 - (ny - 0.16) / 0.68) * 2 - 1));
    return {
      nx,
      ny,
      warmth,
      contrastAxis,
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
    const label = newName.trim() || "未命名预设";
    onCreatePreset(label);
    setNewName("");
  };

  const hoveredPreset = visiblePresets.find((p) => p.id === hoveredId);
  const selectedPreset = visiblePresets.find((p) => p.id === selectedId);
  const mapHeight = compact ? 184 : 280;

  const formatPresetLabel = (name: string) => {
    const trimmed = name.trim();
    if (trimmed.length <= 15) return trimmed;
    const cut = trimmed.slice(0, 14);
    const lastSpace = cut.lastIndexOf(" ");
    const clean = lastSpace >= 6 && /[A-Za-z0-9]$/.test(cut) && /[A-Za-z0-9]/.test(trimmed[14] ?? "")
      ? cut.slice(0, lastSpace)
      : cut.trimEnd();
    return `${clean}…`;
  };

  // 2D 包围盒防碰撞排版（优先级：当前选中 > 悬停 > 其余；
  // 严格避开四向轴标题、全部预设圆点外框、其他已放置标签与画布边界；
  // 任何状态包括悬停/选中均绝不放宽约束，确保全部交互组合下 0 标签互压、0 压圆点、0 压轴标题）
  const labelLayouts = useMemo(() => {
    const VIEW_W = 280;
    const VIEW_H = 200;
    type Box = { left: number; top: number; right: number; bottom: number };
    const overlaps = (a: Box, b: Box) =>
      a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top;

    // 1. 预留四向轴标题安全区（略宽于字形，确保任何视口缩放下 0 像素交叠）
    const axisBoxes: Box[] = [
      { left: 86, top: 0, right: 194, bottom: 20 }, // 硬朗 · 高反差
      { left: 86, top: 180, right: 194, bottom: 200 }, // 柔和 · 空气感
      { left: 0, top: 82, right: 34, bottom: 108 }, // 冷青
      { left: 246, top: 82, right: 280, bottom: 108 }, // 暖金
    ];

    const estimateWidth = (text: string, fontSize: number, bold: boolean) => {
      let w = 0;
      for (const ch of text) {
        if (ch.charCodeAt(0) > 127) {
          w += fontSize * 1.12;
        } else if (/[A-Z0-9]/.test(ch)) {
          w += fontSize * 0.76;
        } else if (/[\s.\-_]/.test(ch)) {
          w += fontSize * 0.45;
        } else {
          w += fontSize * 0.68;
        }
      }
      return w * (bold ? 1.07 : 1.0) + 6;
    };

    const points = visiblePresets.map((p) => {
      const cx = VIEW_W * 0.11 + ((p.warmth + 1) / 2) * (VIEW_W * 0.78);
      const cy = VIEW_H * 0.84 - ((p.contrastAxis + 1) / 2) * (VIEW_H * 0.68);
      const isSelected = selectedId === p.id;
      const isHovered = hoveredId === p.id;
      const priority = isSelected ? 2 : isHovered ? 1 : 0;
      const radius = isHovered ? 7.5 : isSelected ? 6.2 : 4.8;
      const strokeW = isSelected || isHovered ? 1.6 : 1.0;
      return { p, cx, cy, isSelected, isHovered, priority, radius, strokeW };
    });

    // 2. 将所有预设圆点（含外描边与 1.8 单位抗锯齿安全缝）纳入不可突破障碍区
    const dotBoxes: Box[] = points.map((pt) => {
      const pad = pt.radius + pt.strokeW * 0.5 + 1.8;
      return {
        left: pt.cx - pad,
        top: pt.cy - pad,
        right: pt.cx + pad,
        bottom: pt.cy + pad,
      };
    });

    const occupied: Box[] = [...axisBoxes, ...dotBoxes];

    const ordered = [...points].sort((a, b) => b.priority - a.priority);
    const placement = new Map<
      string,
      { visible: boolean; x: number; y: number; anchor: "middle" | "end" | "start"; label: string }
    >();

    const makeBox = (
      x: number,
      y: number,
      anchor: "middle" | "end" | "start",
      w: number,
      fontSize: number,
    ): Box => {
      const left =
        anchor === "middle" ? x - w / 2 : anchor === "start" ? x - 1.5 : x - w + 1.5;
      const right =
        anchor === "middle" ? x + w / 2 : anchor === "start" ? x + w - 1.5 : x + 1.5;
      return {
        left,
        right,
        top: y - fontSize * 1.08 - 1.2,
        bottom: y + fontSize * 0.38 + 1.2,
      };
    };

    for (const item of ordered) {
      const { p, cx, cy, isSelected, isHovered, radius, strokeW } = item;
      const active = isSelected || isHovered;
      const label = formatPresetLabel(p.name);
      if (compact && !active) {
        placement.set(p.id, { visible: false, x: cx, y: cy - 10, anchor: "middle", label });
        continue;
      }
      const fontSize = active ? 8.8 : 7.8;
      const w = estimateWidth(label, fontSize, active);
      const dotPad = radius + strokeW * 0.5 + 1.8;

      const buildRing = (extra: number) => {
        const upY = cy - dotPad - fontSize * 0.38 - 1.8 - extra;
        const dnY = cy + dotPad + fontSize * 1.08 + 1.8 + extra;
        const sideX = dotPad + 2.4 + extra;
        const diagX = dotPad * 0.72 + 2.4 + extra;
        const diagUpY = cy - dotPad * 0.72 - fontSize * 0.38 - 1.8 - extra;
        const diagDnY = cy + dotPad * 0.72 + fontSize * 1.08 + 1.8 + extra;
        const specs: Array<{ x: number; y: number; anchor: "middle" | "end" | "start" }> = [
          // 正上 / 正下 / 正右 / 正左
          { x: cx, y: upY, anchor: "middle" },
          { x: cx, y: dnY, anchor: "middle" },
          { x: cx + sideX, y: cy + fontSize * 0.34, anchor: "start" },
          { x: cx - sideX, y: cy + fontSize * 0.34, anchor: "end" },
          // 四斜角
          { x: cx + diagX, y: diagUpY, anchor: "start" },
          { x: cx - diagX, y: diagUpY, anchor: "end" },
          { x: cx + diagX, y: diagDnY, anchor: "start" },
          { x: cx - diagX, y: diagDnY, anchor: "end" },
        ];
        return specs.map((s) => ({ ...s, box: makeBox(s.x, s.y, s.anchor, w, fontSize) }));
      };

      const candidates = [...buildRing(0), ...buildRing(4.5)];

      const inBounds = (b: Box) =>
        b.left >= 3 && b.right <= VIEW_W - 3 && b.top >= 3 && b.bottom <= VIEW_H - 3;

      const chosen = candidates.find(
        (c) => inBounds(c.box) && !occupied.some((ob) => overlaps(c.box, ob)),
      );

      if (chosen) {
        occupied.push(chosen.box);
        placement.set(p.id, {
          visible: true,
          x: chosen.x,
          y: chosen.y,
          anchor: chosen.anchor,
          label,
        });
      } else {
        // 即使处于选中或悬停状态也严守零碰撞，不强行压圆点或遮挡其他标签；完整名称由图下固定状态条与 title 呈现
        placement.set(p.id, { visible: false, x: cx, y: cy - dotPad - 5, anchor: "middle", label });
      }
    }

    return { points, placement };
  }, [compact, hoveredId, selectedId, visiblePresets]);

  return (
    <div className="flex flex-col gap-2.5">
      <div className="flex flex-col gap-1.5" data-testid="preset-library-header">
        <div className="flex items-center justify-between gap-2">
          <div className="flex min-w-0 items-center gap-1.5">
            <Sparkles size={13} className="shrink-0" style={{ color: "var(--alba-accent)" }} />
            <span className="whitespace-nowrap font-semibold" style={{ color: "var(--alba-text)" }}>
              预设风格库
            </span>
            <span className="whitespace-nowrap text-[10px]" style={{ color: "var(--alba-subtle)" }}>
              ({activePresets.length} 条)
            </span>
          </div>
          {albaBridge.isDesktop() && onImportPresetsFolder && (
            <button
              type="button"
              onClick={onImportPresetsFolder}
              className="flex shrink-0 items-center gap-1 whitespace-nowrap rounded border px-2 py-0.5 text-[10px]"
              style={{
                background: "var(--alba-surface)",
                borderColor: "var(--alba-border-strong)",
                color: "var(--alba-accent)",
              }}
              title="选择本地预设文件夹并批量导入（支持 XMP 与 CUBE 格式）"
            >
              <FolderOpen size={10} />
              导入目录
            </button>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-1 text-[10px]" data-testid="preset-filter-tabs">
          {(["all", "xmp", "cube", "custom"] as const).map((k) => (
            <button
              key={k}
              type="button"
              onClick={() => setFilterKind(k)}
              className="shrink-0 whitespace-nowrap rounded px-2 py-0.5 transition-colors"
              style={{
                background: filterKind === k ? "var(--alba-accent-soft)" : "var(--alba-surface)",
                color: filterKind === k ? "var(--alba-accent)" : "var(--alba-muted)",
              }}
            >
              {k === "all" ? "全部" : k === "custom" ? "自建" : k === "xmp" ? "调色预设" : "色彩滤镜"}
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
          <text data-gene-axis-label="true" x={140} y={12} textAnchor="middle" fill="var(--alba-subtle)" fontSize="9">
            硬朗 · 高反差
          </text>
          <text data-gene-axis-label="true" x={140} y={196} textAnchor="middle" fill="var(--alba-subtle)" fontSize="9">
            柔和 · 空气感
          </text>
          <text data-gene-axis-label="true" x={8} y={96} textAnchor="start" fill="#6b9ed4" fontSize="9">
            冷青
          </text>
          <text data-gene-axis-label="true" x={272} y={96} textAnchor="end" fill="var(--alba-accent)" fontSize="9">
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

          {/* 先绘制全部风格圆点，再在独立顶层绘制文字标签，保证零压字与完整悬停提示 */}
          {labelLayouts.points.map(({ p, cx, cy, isHovered, isSelected, radius }) => {
            const active = isHovered || isSelected;
            const fill =
              p.sourceKind === "cube"
                ? "var(--alba-accent)"
                : p.sourceKind === "custom"
                  ? "var(--alba-ok)"
                  : "#8ea8c3";
            return (
              <g
                key={p.id}
                data-gene-dot-group={p.id}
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
                  setSelectedId(p.id);
                  onApplyPreset(p);
                }}
              >
                <title>{p.name}</title>
                <circle
                  data-gene-dot={p.id}
                  cx={cx}
                  cy={cy}
                  r={radius}
                  fill={fill}
                  opacity={active ? 1 : 0.85}
                  stroke={active ? "var(--alba-text)" : "rgba(0,0,0,0.4)"}
                  strokeWidth={active ? 1.6 : 1}
                />
              </g>
            );
          })}
          {labelLayouts.points.map(({ p, isHovered, isSelected }) => {
            const layout = labelLayouts.placement.get(p.id);
            if (!layout?.visible) return null;
            const active = isHovered || isSelected;
            return (
              <text
                key={`lbl-${p.id}`}
                data-gene-label={p.id}
                x={layout.x}
                y={layout.y}
                textAnchor={layout.anchor}
                fill="var(--alba-text)"
                fontSize={active ? "8.8" : "7.8"}
                fontWeight={active ? "600" : "400"}
                className="pointer-events-none"
              >
                {layout.label}
              </text>
            );
          })}
        </svg>

        <div
          className="flex flex-wrap items-center justify-between gap-1.5 border-t px-2.5 py-1.5 text-[10px]"
          style={{ borderColor: "var(--alba-border)", color: "var(--alba-muted)" }}
        >
          <span
            className="min-w-0 truncate"
            data-testid="preset-scatter-status"
            title={
              hoveredPreset
                ? hoveredPreset.name
                : selectedPreset
                  ? selectedPreset.name
                  : undefined
            }
          >
            {hoveredPreset
              ? `悬停预览：${hoveredPreset.name}`
              : draggingPlane
                ? "正在混合周边风格 · 实时预览"
                : selectedPreset
                  ? `已选预设：${selectedPreset.name}`
                  : "悬停圆点或拖动空白处实时预览，单击应用"}
          </span>
          <span className="flex shrink-0 items-center gap-2 whitespace-nowrap">
            <span style={{ color: "var(--alba-accent)" }}>● 色彩滤镜</span>
            <span style={{ color: "#8ea8c3" }}>● 调色预设</span>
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
          placeholder="保存当前效果为预设（允许重名）…"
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
          {showTrashed ? `预设回收站 (${trashedPresets.length})` : "预设清单"}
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

      <div className={`${compact ? "max-h-40" : "max-h-[340px]"} space-y-1 overflow-y-auto pr-0.5`}>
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
                disabled={Boolean(p.missingLut)}
                onClick={() => {
                  if (p.missingLut) return;
                  setSelectedId(p.id);
                  onApplyPreset(p);
                }}
                className="flex min-w-0 flex-1 items-center gap-1.5 text-left disabled:cursor-not-allowed disabled:opacity-60"
              >
                <span className="truncate font-medium" style={{ color: "var(--alba-text)" }}>
                  {p.name}
                </span>
                {p.missingLut && (
                  <span
                    data-testid={`preset-missing-lut-${p.id}`}
                    className="shrink-0 rounded px-1 text-[9px] font-semibold"
                    style={{
                      background: "rgba(224,90,79,0.18)",
                      color: "var(--alba-danger)",
                    }}
                  >
                    缺失资源
                  </span>
                )}
                <span
                  className="shrink-0 rounded px-1 text-[9px] uppercase"
                  style={{
                    background: "var(--alba-panel)",
                    color: "var(--alba-subtle)",
                  }}
                >
                  {p.sourceKind === "custom" ? "自建" : p.sourceKind === "xmp" ? "预设" : "滤镜"}
                </span>
              </button>
              <button
                type="button"
                onClick={() => onTrashPreset(p.id)}
                title="移入回收站（可随时恢复）"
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
