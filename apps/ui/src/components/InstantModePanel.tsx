import React, { useMemo } from "react";
import {
  Download,
  Film,
  Frame,
  Grid,
  Layers,
  Sparkles,
  Sun,
  Wand2,
} from "lucide-react";
import { GlassButton } from "@/components/liquid-glass";
import type { GeneratedScene } from "../canvas/syntheticAssets";
import {
  buildSixLookVariants,
  renderRecipeThumbnailCached,
} from "../lib/recipePreviewRenderer";
import {
  cloneDefaultRecipe,
  normalizeRecipe,
  type DevelopRecipe,
} from "../types/alba";

interface InstantModePanelProps {
  photoId: string;
  scene: GeneratedScene;
  activeRecipe: DevelopRecipe;
  onPreviewRecipe: (recipe: DevelopRecipe | null, label?: string) => void;
  onApplyRecipe: (recipe: DevelopRecipe, branchLabel: string, styleId?: string) => void;
  onOpenCreativeOp: (opId: string) => void;
  onOpenExport: () => void;
  onSwitchToPro: () => void;
  onOpenHyperLab: () => void;
}

export const InstantModePanel: React.FC<InstantModePanelProps> = ({
  photoId,
  scene,
  activeRecipe,
  onPreviewRecipe,
  onApplyRecipe,
  onOpenCreativeOp,
  onOpenExport,
  onSwitchToPro,
  onOpenHyperLab,
}) => {
  // 始终基于干净中性原片基线构建 6 大流派，绝不继承当前画布的过曝/偏色状态！
  const variants = useMemo(
    () => buildSixLookVariants(cloneDefaultRecipe()),
    [],
  );

  // 缓存渲染 6 张缩略图，仅随当前照片原底图变化重算，确保切换极简态零卡顿
  const renderedCards = useMemo(
    () =>
      variants.map((v) => ({
        ...v,
        thumbUrl: renderRecipeThumbnailCached(photoId, scene, v.recipe),
      })),
    [photoId, scene, variants],
  );

  const applySmartBoost = (kind: "crisp" | "highlights" | "film") => {
    // 基于原片中性基线或保留几何/蒙版进行智能增强，防止反复叠加过曝
    const neutralBase = normalizeRecipe({
      ...cloneDefaultRecipe(),
      geometry: activeRecipe.geometry,
      masks: activeRecipe.masks,
      spots: activeRecipe.spots,
    });
    if (kind === "crisp") {
      onApplyRecipe(
        normalizeRecipe({
          ...neutralBase,
          exposureEv: 0.28,
          highlights: -36,
          shadows: 36,
          contrast: 12,
          vibrance: 18,
          toneMapper: "agx",
          detail: {
            ...neutralBase.detail,
            clarity: 16,
            dehaze: 10,
          },
        }),
        "快速 · 一键通透提亮",
      );
    } else if (kind === "highlights") {
      onApplyRecipe(
        normalizeRecipe({
          ...neutralBase,
          exposureEv: -0.15,
          highlights: -68,
          whites: -14,
          shadows: 24,
          toneMapper: "agx",
        }),
        "快速 · 一键高光救回",
      );
    } else {
      onApplyRecipe(
        normalizeRecipe({
          ...neutralBase,
          contrast: 20,
          highlights: -28,
          shadows: 16,
          tempOffset: 10,
          vibrance: 14,
          toneMapper: "filmic",
          lutId: "kodak-2383",
          lutStrength: 62,
          effects: {
            ...neutralBase.effects,
            vignetteAmount: -16,
            grainAmount: 22,
          },
        }),
        "快速 · 一键胶片氛围",
      );
    }
  };

  return (
    <div className="space-y-3.5" data-testid="instant-mode-panel">
      {/* 标题引导 */}
      <div
        className="rounded-xl border p-2.5"
        style={{
          background: "var(--alba-surface)",
          borderColor: "var(--alba-border)",
        }}
      >
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-1.5">
            <Sparkles size={13} style={{ color: "var(--alba-accent)" }} />
            <span className="text-[12px] font-semibold">快速一键出片</span>
          </div>
          <button
            type="button"
            onClick={onSwitchToPro}
            className="text-[10px] hover:underline"
            style={{ color: "var(--alba-accent)" }}
          >
            切换专业调色 →
          </button>
        </div>
        <p className="mt-1 mb-0 text-[10px]" style={{ color: "var(--alba-muted)" }}>
          基于原片实时生成 6 种精选风格，悬停即可在画布预览，点击立即套用。
        </p>
      </div>

      {/* 1. 6 流派真实实时渲染缩略图视觉卡片 */}
      <div>
        <div className="mb-1.5 flex items-center justify-between text-[11px] font-semibold">
          <span>精选风格 · 实时预览</span>
          <button
            type="button"
            onClick={onOpenHyperLab}
            className="text-[10px] font-normal hover:underline"
            style={{ color: "var(--alba-muted)" }}
          >
            风格混合器…
          </button>
        </div>
        <div className="grid grid-cols-2 gap-2">
          {renderedCards.map((card) => (
            <button
              key={card.id}
              type="button"
              data-testid={`instant-look-${card.id}`}
              onMouseEnter={() => {
                // 悬停预览完整干净流派（保留当前几何裁切），绝不叠在当前过曝配方上
                onPreviewRecipe(
                  normalizeRecipe({
                    ...card.recipe,
                    geometry: activeRecipe.geometry,
                  }),
                  card.name,
                );
              }}
              onMouseLeave={() => onPreviewRecipe(null)}
              onClick={() => {
                onPreviewRecipe(null);
                onApplyRecipe(
                  normalizeRecipe({
                    ...card.recipe,
                    geometry: activeRecipe.geometry,
                  }),
                  `精选风格 · ${card.name}`,
                  card.id,
                );
              }}
              className="group overflow-hidden rounded-xl border text-left transition-all hover:-translate-y-0.5"
              style={{
                background: "var(--alba-surface)",
                borderColor: "var(--alba-border)",
              }}
            >
              <div className="relative aspect-[3/2] w-full overflow-hidden bg-black/30">
                <img
                  src={card.thumbUrl}
                  alt={card.name}
                  className="h-full w-full object-cover transition-transform duration-300 group-hover:scale-105"
                />
                <span
                  className="absolute right-1.5 bottom-1.5 h-2 w-2 rounded-full shadow"
                  style={{ background: card.accent }}
                />
              </div>
              <div className="px-2 py-1.5">
                <div className="truncate text-[11px] font-semibold" style={{ color: "var(--alba-text)" }}>
                  {card.name}
                </div>
                <div className="truncate text-[9px]" style={{ color: "var(--alba-muted)" }}>
                  {card.tagline}
                </div>
              </div>
            </button>
          ))}
        </div>
      </div>

      {/* 2. 3 个一键智能增强大按钮 */}
      <div>
        <div className="mb-1.5 text-[11px] font-semibold">一键智能光影增强</div>
        <div className="space-y-1.5">
          <button
            type="button"
            data-testid="instant-boost-crisp"
            onClick={() => applySmartBoost("crisp")}
            className="flex w-full items-center justify-between rounded-xl border px-3 py-2.5 text-left transition-colors hover:opacity-95"
            style={{
              background: "var(--alba-accent-soft)",
              borderColor: "var(--alba-accent)",
            }}
          >
            <div className="flex items-center gap-2">
              <Sun size={15} style={{ color: "var(--alba-accent)" }} />
              <div>
                <div className="text-[11px] font-semibold" style={{ color: "var(--alba-accent)" }}>
                  一键通透提亮
                </div>
                <div className="text-[9px]" style={{ color: "var(--alba-muted)" }}>
                  提亮暗部层次 · 去灰通透 · 柔和护高光
                </div>
              </div>
            </div>
            <Wand2 size={13} style={{ color: "var(--alba-accent)" }} />
          </button>

          <button
            type="button"
            data-testid="instant-boost-highlights"
            onClick={() => applySmartBoost("highlights")}
            className="flex w-full items-center justify-between rounded-xl border px-3 py-2.5 text-left transition-colors hover:opacity-95"
            style={{
              background: "var(--alba-surface)",
              borderColor: "var(--alba-border-strong)",
            }}
          >
            <div className="flex items-center gap-2">
              <Sparkles size={15} style={{ color: "#68c78a" }} />
              <div>
                <div className="text-[11px] font-semibold" style={{ color: "var(--alba-text)" }}>
                  一键高光救回
                </div>
                <div className="text-[9px]" style={{ color: "var(--alba-muted)" }}>
                  自然压回雪峰、天空与逆光过曝细节
                </div>
              </div>
            </div>
            <span className="font-mono text-[9px]" style={{ color: "var(--alba-subtle)" }}>
              护高光
            </span>
          </button>

          <button
            type="button"
            data-testid="instant-boost-film"
            onClick={() => applySmartBoost("film")}
            className="flex w-full items-center justify-between rounded-xl border px-3 py-2.5 text-left transition-colors hover:opacity-95"
            style={{
              background: "var(--alba-surface)",
              borderColor: "var(--alba-border-strong)",
            }}
          >
            <div className="flex items-center gap-2">
              <Film size={15} style={{ color: "#5fa8d3" }} />
              <div>
                <div className="text-[11px] font-semibold" style={{ color: "var(--alba-text)" }}>
                  一键胶片氛围
                </div>
                <div className="text-[9px]" style={{ color: "var(--alba-muted)" }}>
                  电影胶片色调 + 细腻颗粒 + 柔和暗角
                </div>
              </div>
            </div>
            <span className="font-mono text-[9px]" style={{ color: "var(--alba-subtle)" }}>
              胶片
            </span>
          </button>
        </div>
      </div>

      {/* 3. 4 个快捷直达工坊与导出 */}
      <div>
        <div className="mb-1.5 text-[11px] font-semibold">快捷入口 · 拼图与导出</div>
        <div className="grid grid-cols-2 gap-1.5">
          <button
            type="button"
            onClick={() => onOpenCreativeOp("grid")}
            className="flex items-center gap-1.5 rounded-lg border px-2.5 py-2 text-left text-[10px] font-medium transition-colors"
            style={{
              background: "var(--alba-surface)",
              borderColor: "var(--alba-border)",
              color: "var(--alba-text)",
            }}
          >
            <Grid size={13} style={{ color: "var(--alba-accent)" }} />
            <span>九宫格 / 无缝长图</span>
          </button>

          <button
            type="button"
            onClick={() => onOpenCreativeOp("story")}
            className="flex items-center gap-1.5 rounded-lg border px-2.5 py-2 text-left text-[10px] font-medium transition-colors"
            style={{
              background: "var(--alba-surface)",
              borderColor: "var(--alba-border)",
              color: "var(--alba-text)",
            }}
          >
            <Frame size={13} style={{ color: "var(--alba-accent)" }} />
            <span>画廊与相机相框</span>
          </button>

          <button
            type="button"
            onClick={() => onOpenCreativeOp("double_exposure")}
            className="flex items-center gap-1.5 rounded-lg border px-2.5 py-2 text-left text-[10px] font-medium transition-colors"
            style={{
              background: "var(--alba-surface)",
              borderColor: "var(--alba-border)",
              color: "var(--alba-text)",
            }}
          >
            <Layers size={13} style={{ color: "var(--alba-accent)" }} />
            <span>双重曝光</span>
          </button>

          <GlassButton
            size="sm"
            material="tinted"
            onClick={onOpenExport}
            icon={<Download />}
            iconPosition="start"
            className="w-full rounded-xl bg-[#c98434] px-2.5 text-[11px] text-white dark:bg-[#e2b478] dark:text-[#18181a]"
          >
            一键导出
          </GlassButton>
        </div>
      </div>
    </div>
  );
};
