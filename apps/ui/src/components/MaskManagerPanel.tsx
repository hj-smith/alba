import React, { useState } from "react";
import {
  CircleDot,
  CloudSun,
  Contrast,
  Eye,
  EyeOff,
  FlipHorizontal2,
  Layers,
  Palette,
  Pencil,
  RotateCcw,
  Sliders,
  Sparkles,
  Trash2,
  User,
} from "lucide-react";
import {
  DEFAULT_MASK_ADJUSTMENTS,
  type LocalMaskKind,
  type LocalMaskLayer,
  type MaskAdjustments,
} from "../types/alba";
import { GlassButton } from "@/components/liquid-glass";
import { DevelopSlider } from "./DevelopSlider";

interface MaskManagerPanelProps {
  masks: LocalMaskLayer[];
  selectedMaskId: string | null;
  showMaskOverlay: boolean;
  onSelectMask: (id: string | null) => void;
  onToggleMaskOverlay: () => void;
  onChangeMasks: (next: LocalMaskLayer[]) => void;
}

const MASK_PRESET_CREATORS: Array<{
  kind: LocalMaskKind;
  label: string;
  short: string;
  icon: React.ReactNode;
}> = [
  { kind: "linear", label: "线性渐变", short: "线性", icon: <Sliders size={11} /> },
  { kind: "radial", label: "圆形渐变", short: "圆形", icon: <CircleDot size={11} /> },
  { kind: "luma_range", label: "按亮度选区", short: "按亮度", icon: <Contrast size={11} /> },
  { kind: "color_range", label: "按颜色选区", short: "按颜色", icon: <Palette size={11} /> },
  { kind: "ai_sky", label: "天空", short: "天空", icon: <CloudSun size={11} /> },
  { kind: "ai_subject", label: "主体", short: "主体", icon: <User size={11} /> },
];

export function createDefaultMask(kind: LocalMaskKind, index: number): LocalMaskLayer {
  const names: Record<LocalMaskKind, string> = {
    linear: `线性渐变 ${index}`,
    radial: `圆形渐变 ${index}`,
    luma_range: `按亮度选区 ${index}`,
    color_range: `按颜色选区 ${index}`,
    ai_sky: `天空 ${index}`,
    ai_subject: `主体 ${index}`,
  };
  return {
    id: `mask-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    name: names[kind],
    kind,
    enabled: true,
    invert: false,
    opacity: 100,
    x1: 0.5,
    y1: 0.14,
    x2: 0.5,
    y2: 0.62,
    cx: 0.5,
    cy: 0.48,
    rx: 0.28,
    ry: 0.24,
    angleDeg: 0,
    feather: 55,
    lumaMin: 55,
    lumaMax: 100,
    lumaFeather: 18,
    targetHue: 215,
    hueTolerance: 42,
    minSat: 15,
    colorFeather: 35,
    adjustments: {
      ...DEFAULT_MASK_ADJUSTMENTS,
      exposureEv: kind === "ai_sky" ? -0.35 : kind === "ai_subject" ? 0.25 : 0,
    },
  };
}

export const MaskManagerPanel: React.FC<MaskManagerPanelProps> = ({
  masks,
  selectedMaskId,
  showMaskOverlay,
  onSelectMask,
  onToggleMaskOverlay,
  onChangeMasks,
}) => {
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState("");

  const selected = masks.find((m) => m.id === selectedMaskId) ?? masks[0] ?? null;

  const handleAddMask = (kind: LocalMaskKind) => {
    const nextLayer = createDefaultMask(kind, masks.length + 1);
    onChangeMasks([...masks, nextLayer]);
    onSelectMask(nextLayer.id);
  };

  const patchLayer = (id: string, patch: Partial<LocalMaskLayer>) => {
    onChangeMasks(masks.map((m) => (m.id === id ? { ...m, ...patch } : m)));
  };

  const patchAdj = (id: string, patch: Partial<MaskAdjustments>) => {
    onChangeMasks(
      masks.map((m) =>
        m.id === id ? { ...m, adjustments: { ...m.adjustments, ...patch } } : m,
      ),
    );
  };

  const deleteLayer = (id: string) => {
    const rest = masks.filter((m) => m.id !== id);
    onChangeMasks(rest);
    if (selectedMaskId === id) {
      onSelectMask(rest[0]?.id ?? null);
    }
  };

  const commitRename = (id: string) => {
    const trimmed = renameDraft.trim();
    if (trimmed) {
      patchLayer(id, { name: trimmed });
    }
    setRenamingId(null);
  };

  return (
    <div className="space-y-3" data-testid="mask-manager-panel">
      {/* 顶部标题 + O 键红膜叠加液态玻璃开关 */}
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 text-[11px] font-semibold">
          <Layers size={13} style={{ color: "var(--alba-accent)" }} />
          <span>局部调整 ({masks.length} 层)</span>
        </div>
        <GlassButton
          size="sm"
          material="tinted"
          data-testid="mask-overlay-toggle"
          onClick={onToggleMaskOverlay}
          title="显示或隐藏红色选区叠加预览 (快捷键 O)"
          className={`!px-2.5 text-[10px] ${
            showMaskOverlay
              ? "bg-[#d64e44] text-white dark:bg-[#c8463d] dark:text-white"
              : "bg-white/90 text-[#57575e] dark:bg-[#2d2d34] dark:text-[#b4b4bc]"
          }`}
        >
          <span
            className="inline-block h-1.5 w-1.5 rounded-full"
            style={{ background: showMaskOverlay ? "#ffffff" : "var(--alba-subtle)" }}
          />
          选区预览 (O)
        </GlassButton>
      </div>

      {/* 超出 GPU 实时预览预算时的克制提示徽标（数据模型与保存/导出 100% 保留全部层） */}
      {masks.length > 8 && (
        <div
          data-testid="mask-budget-notice"
          className="rounded-lg border px-2.5 py-1.5 text-[10px]"
          style={{
            background: "var(--alba-accent-soft)",
            borderColor: "var(--alba-accent)",
            color: "var(--alba-text)",
          }}
        >
          画布预览前 8 层蒙版，保存与导出完整保留全部 {masks.length} 层
        </div>
      )}

      {/* 一键新建 6 类蒙版 */}
      <div className="grid grid-cols-3 gap-1">
        {MASK_PRESET_CREATORS.map((item) => (
          <button
            key={item.kind}
            type="button"
            data-testid={`mask-add-${item.kind}`}
            onClick={() => handleAddMask(item.kind)}
            title={`新建${item.label}（画布实时预览前 8 层，保存与导出完整保留全部层）`}
            className="flex items-center justify-center gap-1 rounded-md border py-1.5 text-[10px] font-medium transition-colors"
            style={{
              background: "var(--alba-surface)",
              borderColor: "var(--alba-border)",
              color: "var(--alba-text)",
            }}
          >
            <span style={{ color: "var(--alba-accent)" }}>{item.icon}</span>
            <span>{item.short}</span>
          </button>
        ))}
      </div>

      {/* 图层列表（支持重名、改名、显隐、反转、删除） */}
      {masks.length === 0 ? (
        <div
          className="rounded-lg border border-dashed p-3.5 text-center text-[11px]"
          style={{
            borderColor: "var(--alba-border-strong)",
            color: "var(--alba-muted)",
          }}
        >
          <Sparkles size={16} className="mx-auto mb-1 opacity-60" />
          <div>点击上方按钮新建局部蒙版</div>
          <div className="mt-0.5 text-[10px]" style={{ color: "var(--alba-subtle)" }}>
            支持在画布直接拖动线性或圆形控点，按 O 随时查看红色选区范围
          </div>
        </div>
      ) : (
        <div className="space-y-1">
          {masks.map((m) => {
            const isSel = selected?.id === m.id;
            return (
              <div
                key={m.id}
                onClick={() => onSelectMask(m.id)}
                data-testid={`mask-layer-${m.kind}`}
                className="flex cursor-pointer items-center justify-between gap-1 rounded-lg border px-2 py-1.5 transition-colors"
                style={{
                  background: isSel ? "var(--alba-accent-soft)" : "var(--alba-surface)",
                  borderColor: isSel ? "var(--alba-accent)" : "var(--alba-border)",
                }}
              >
                <div className="min-w-0 flex-1">
                  {renamingId === m.id ? (
                    <input
                      type="text"
                      value={renameDraft}
                      autoFocus
                      onChange={(e) => setRenameDraft(e.target.value)}
                      onBlur={() => commitRename(m.id)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") commitRename(m.id);
                        if (e.key === "Escape") setRenamingId(null);
                      }}
                      onClick={(e) => e.stopPropagation()}
                      className="w-full rounded border px-1 py-0.5 text-[11px] outline-none"
                      style={{
                        background: "var(--alba-panel)",
                        borderColor: "var(--alba-accent)",
                        color: "var(--alba-text)",
                      }}
                    />
                  ) : (
                    <div
                      onDoubleClick={(e) => {
                        e.stopPropagation();
                        setRenamingId(m.id);
                        setRenameDraft(m.name);
                      }}
                      className="truncate text-[11px] font-medium"
                      style={{
                        color: m.enabled ? "var(--alba-text)" : "var(--alba-subtle)",
                        textDecoration: m.enabled ? "none" : "line-through",
                      }}
                      title="双击重命名（允许重名）"
                    >
                      {m.name}
                    </div>
                  )}
                  <div className="text-[9px]" style={{ color: "var(--alba-subtle)" }}>
                    {m.invert ? "已反转 · " : ""}不透明度 {m.opacity}%
                  </div>
                </div>

                <div className="flex items-center gap-0.5" onClick={(e) => e.stopPropagation()}>
                  <button
                    type="button"
                    onClick={() => {
                      setRenamingId(m.id);
                      setRenameDraft(m.name);
                    }}
                    title="重命名（允许重名）"
                    className="rounded p-1 hover:opacity-80"
                    style={{ color: "var(--alba-muted)" }}
                  >
                    <Pencil size={11} />
                  </button>
                  <button
                    type="button"
                    onClick={() => patchLayer(m.id, { invert: !m.invert })}
                    title="反选区域"
                    className="rounded p-1"
                    style={{
                      color: m.invert ? "var(--alba-accent)" : "var(--alba-muted)",
                    }}
                  >
                    <FlipHorizontal2 size={11} />
                  </button>
                  <button
                    type="button"
                    onClick={() => patchLayer(m.id, { enabled: !m.enabled })}
                    title={m.enabled ? "隐藏该蒙版" : "显示该蒙版"}
                    className="rounded p-1"
                    style={{
                      color: m.enabled ? "var(--alba-text)" : "var(--alba-subtle)",
                    }}
                  >
                    {m.enabled ? <Eye size={11} /> : <EyeOff size={11} />}
                  </button>
                  <button
                    type="button"
                    onClick={() => deleteLayer(m.id)}
                    title="删除蒙版"
                    className="rounded p-1 hover:opacity-80"
                    style={{ color: "var(--alba-danger)" }}
                  >
                    <Trash2 size={11} />
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* 选中层参数与全套局部调色 */}
      {selected && (
        <div
          className="space-y-2 rounded-lg border p-2.5"
          style={{
            background: "var(--alba-surface)",
            borderColor: "var(--alba-border)",
          }}
        >
          <div className="flex items-center justify-between text-[10px]">
            <span className="font-semibold" style={{ color: "var(--alba-accent)" }}>
              {selected.name} · 局部参数
            </span>
            <button
              type="button"
              onClick={() => patchLayer(selected.id, { adjustments: { ...DEFAULT_MASK_ADJUSTMENTS } })}
              className="flex items-center gap-0.5 hover:opacity-80"
              style={{ color: "var(--alba-muted)" }}
            >
              <RotateCcw size={9} />
              重置调色
            </button>
          </div>

          <DevelopSlider
            label="不透明度"
            value={selected.opacity}
            min={0}
            max={100}
            defaultValue={100}
            unit="%"
            onChange={(v) => patchLayer(selected.id, { opacity: v })}
          />

          {/* 蒙版形状/范围专属滑块 */}
          {selected.kind === "radial" && (
            <>
              <DevelopSlider
                label="羽化"
                value={selected.feather}
                min={5}
                max={100}
                defaultValue={55}
                unit="%"
                onChange={(v) => patchLayer(selected.id, { feather: v })}
              />
              <DevelopSlider
                label="旋转角度"
                value={selected.angleDeg}
                min={-180}
                max={180}
                defaultValue={0}
                unit="°"
                onChange={(v) => patchLayer(selected.id, { angleDeg: v })}
              />
            </>
          )}

          {selected.kind === "luma_range" && (
            <>
              <DevelopSlider
                label="亮度下限"
                value={selected.lumaMin}
                min={0}
                max={95}
                defaultValue={55}
                unit="%"
                onChange={(v) =>
                  patchLayer(selected.id, {
                    lumaMin: Math.min(v, selected.lumaMax - 2),
                  })
                }
              />
              <DevelopSlider
                label="亮度上限"
                value={selected.lumaMax}
                min={5}
                max={100}
                defaultValue={100}
                unit="%"
                onChange={(v) =>
                  patchLayer(selected.id, {
                    lumaMax: Math.max(v, selected.lumaMin + 2),
                  })
                }
              />
              <DevelopSlider
                label="过渡羽化"
                value={selected.lumaFeather}
                min={2}
                max={50}
                defaultValue={18}
                unit="%"
                onChange={(v) => patchLayer(selected.id, { lumaFeather: v })}
              />
            </>
          )}

          {selected.kind === "color_range" && (
            <>
              <DevelopSlider
                label="目标色相"
                value={selected.targetHue}
                min={0}
                max={360}
                defaultValue={215}
                unit="°"
                trackGradient="linear-gradient(90deg,#e34a46,#e8883c,#e4c943,#52bd68,#3bbab8,#4a86e8,#9360e6,#da52a8,#e34a46)"
                onChange={(v) => patchLayer(selected.id, { targetHue: v })}
              />
              <DevelopSlider
                label="色相容差"
                value={selected.hueTolerance}
                min={5}
                max={120}
                defaultValue={42}
                unit="°"
                onChange={(v) => patchLayer(selected.id, { hueTolerance: v })}
              />
              <DevelopSlider
                label="最小饱和度"
                value={selected.minSat}
                min={0}
                max={100}
                defaultValue={15}
                unit="%"
                onChange={(v) => patchLayer(selected.id, { minSat: v })}
              />
            </>
          )}

          {(selected.kind === "ai_sky" || selected.kind === "ai_subject") && (
            <DevelopSlider
              label="边缘羽化"
              value={selected.feather}
              min={8}
              max={100}
              defaultValue={55}
              unit="%"
              onChange={(v) => patchLayer(selected.id, { feather: v })}
            />
          )}

          {/* 独立局部调色 8 项 */}
          <div className="border-t pt-1.5" style={{ borderColor: "var(--alba-border)" }}>
            <DevelopSlider
              label="曝光"
              value={selected.adjustments.exposureEv}
              min={-4}
              max={4}
              step={0.05}
              precision={2}
              unit=" EV"
              onChange={(v) => patchAdj(selected.id, { exposureEv: v })}
            />
            <DevelopSlider
              label="对比度"
              value={selected.adjustments.contrast}
              min={-100}
              max={100}
              onChange={(v) => patchAdj(selected.id, { contrast: v })}
            />
            <DevelopSlider
              label="高光"
              value={selected.adjustments.highlights}
              min={-100}
              max={100}
              onChange={(v) => patchAdj(selected.id, { highlights: v })}
            />
            <DevelopSlider
              label="阴影"
              value={selected.adjustments.shadows}
              min={-100}
              max={100}
              onChange={(v) => patchAdj(selected.id, { shadows: v })}
            />
            <DevelopSlider
              label="色温"
              value={selected.adjustments.tempOffset}
              min={-100}
              max={100}
              trackGradient="linear-gradient(90deg, #4f86c6 0%, #7d7d84 50%, #e0a354 100%)"
              onChange={(v) => patchAdj(selected.id, { tempOffset: v })}
            />
            <DevelopSlider
              label="色调"
              value={selected.adjustments.tintOffset}
              min={-100}
              max={100}
              trackGradient="linear-gradient(90deg, #4ba86a 0%, #7d7d84 50%, #c864b4 100%)"
              onChange={(v) => patchAdj(selected.id, { tintOffset: v })}
            />
            <DevelopSlider
              label="饱和度"
              value={selected.adjustments.saturation}
              min={-100}
              max={100}
              onChange={(v) => patchAdj(selected.id, { saturation: v })}
            />
            <DevelopSlider
              label="清晰度"
              value={selected.adjustments.clarity}
              min={-100}
              max={100}
              onChange={(v) => patchAdj(selected.id, { clarity: v })}
            />
          </div>
        </div>
      )}
    </div>
  );
};
