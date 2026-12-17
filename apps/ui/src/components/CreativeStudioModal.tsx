import React, { useEffect, useMemo, useState } from "react";
import {
  ArrowDown,
  ArrowUp,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  FolderOpen,
  Grid,
  ImagePlus,
  Layers,
  Pause,
  Play,
  Sparkles,
  Trash2,
  Wand2,
  X,
} from "lucide-react";
import {
  albaBridge,
  type ComputationalMergeResultDto,
  type ExecutorModelDto,
  type FreeformLayerRequestDto,
} from "../lib/tauriBridge";
import {
  filterCodexImageModels,
  resolveCodexImageModel,
} from "../lib/codexImageModels";
import { GlassButton } from "@/components/liquid-glass";
import { AlbaGlassTabs } from "./AlbaGlassPrimitives";
import { useAccessibleModal } from "../lib/useAccessibleModal";
import type { PhotoAsset } from "../types/alba";

interface CreativeStudioModalProps {
  open: boolean;
  photos: PhotoAsset[];
  initialSelectedIds: string[];
  initialOpId?: string | null;
  extraInitialPaths?: string[];
  defaultCodexImageModel?: string;
  onCodexImageModelChange?: (model: string) => void;
  onClose: () => void;
  onToast: (msg: string) => void;
}

type StudioTier = "tier1" | "tier2" | "tier3" | "tier4";

interface OpCard {
  id: string;
  tier: StudioTier;
  label: string;
  desc: string;
  minFiles: number;
  modeDefault?: string;
}

const OP_CARDS: OpCard[] = [
  // 日常拼图
  { id: "grid", tier: "tier1", label: "宫格拼图与长图", desc: "自由行列网格、圆角、间距、适配方式与自动主色背景", minFiles: 1, modeDefault: "grid" },
  { id: "hstrip", tier: "tier1", label: "横向无缝长图", desc: "无缝横向拼接，适合横幅画廊与电影长卷", minFiles: 2, modeDefault: "hstrip" },
  { id: "vstrip", tier: "tier1", label: "竖向无缝长图", desc: "小红书、朋友圈一键竖向无缝长图拼接", minFiles: 2, modeDefault: "vstrip" },
  { id: "story", tier: "tier1", label: "画廊相框与相机铭牌", desc: "拍立得、哈苏、电影三联画，自动显示拍摄参数铭牌与水印", minFiles: 1, modeDefault: "polaroid" },
  { id: "double_exposure", tier: "tier1", label: "双重曝光", desc: "滤色、变亮、柔光与剪影叠影，自动协调两张图色调", minFiles: 2, modeDefault: "screen" },
  // 专业合成
  { id: "hdr", tier: "tier2", label: "HDR 高动态合成", desc: "多张不同曝光照片自动对齐合成，同时保留高光与暗部细节", minFiles: 2 },
  { id: "pano", tier: "tier2", label: "全景无缝拼接", desc: "自动对齐多张照片、统一曝光并自然过渡接缝", minFiles: 2 },
  { id: "stack", tier: "tier2", label: "多帧降噪与去人流", desc: "连拍对齐降噪，自动抹除路人、飞机轨迹与噪点", minFiles: 2 },
  { id: "focus_stack", tier: "tier2", label: "全清晰景深合成", desc: "微距与风光多焦点照片合成，前后景通通清晰锐利", minFiles: 2 },
  { id: "freeform", tier: "tier2", label: "多图无缝合成", desc: "自动匹配光线与色调，每层支持独立位置、缩放、旋转与选区", minFiles: 2 },
  { id: "time_slice", tier: "tier2", label: "日夜时光切片", desc: "同机位黄昏、蓝调到星空 6 方向柔和渐变融合", minFiles: 2, modeDefault: "time_slice" },
  { id: "star_trails", tier: "tier2", label: "延时星轨合成", desc: "保留明亮星点与烟花尾迹，支持自然拖尾衰减效果", minFiles: 2, modeDefault: "star_trails" },
  { id: "nd1000", tier: "tier2", label: "多帧降噪与流云", desc: "无需减光镜，多张合成丝绸水流与流动云海", minFiles: 2, modeDefault: "nd1000" },
  { id: "strobe", tier: "tier2", label: "动态频闪残影", desc: "自动提取连拍中的多个运动瞬间，合成定格轨迹大片", minFiles: 2, modeDefault: "strobe" },
  // 超清重塑
  { id: "super_fusion", tier: "tier3", label: "AI 改图超清还原", desc: "保留原片清晰细节与纹理，将真实画质融合回 AI 改图结果", minFiles: 2 },
  { id: "super_res", tier: "tier3", label: "手持多帧超高清", desc: "多张手持连拍对齐重建，提升画面清晰度与色彩细节", minFiles: 2 },
  { id: "retarget", tier: "tier3", label: "智能改画幅", desc: "调整为 16:9 或 4:5 等比例时，自动保护主体不变形", minFiles: 1 },
  // 创意特效
  { id: "best_moment", tier: "tier4", label: "连拍最佳瞬间合成", desc: "自动对齐多张连拍，挑出每个区域最清晰的画面无缝拼接", minFiles: 2 },
  { id: "material_transfer", tier: "tier4", label: "材质与光斑迁移", desc: "将纸纹、油画笔触或真实光斑自然叠加到主图上", minFiles: 2, modeDefault: "combined" },
  { id: "multi_style", tier: "tier4", label: "多图氛围融合", desc: "按各自权重融合多张参考图的色调与氛围，打造专属风格", minFiles: 2 },
  { id: "parallax", tier: "tier4", label: "3D 立体微动照片", desc: "自动生成 4–16 帧立体微动序列，支持鼠标左右划动预览", minFiles: 1 },
];

const BG_SWATCHES = [
  { id: "auto", label: "自动主色", color: "linear-gradient(135deg,#e2b478,#5fa8d3)" },
  { id: "#FFFFFF", label: "纸白", color: "#FFFFFF" },
  { id: "#F5EFE6", label: "暖纸", color: "#F5EFE6" },
  { id: "#222225", label: "暗房灰", color: "#222225" },
  { id: "#0B0B0D", label: "纯黑", color: "#0B0B0D" },
];

function makeDefaultLayer(path: string, idx: number): FreeformLayerRequestDto {
  const name = path.split(/[\\/]/).pop() ?? `图层 ${idx + 1}`;
  return {
    path,
    name,
    center: [0.5, 0.5],
    scale: [1.0, 1.0],
    rotation_deg: 0,
    opacity: 0.92,
    edge_feather_px: 4,
    blend_mode: "normal",
    mask_kind: "linear",
    mask_start: [0.5, 0.0],
    mask_end: [0.5, 0.65],
    mask_center: [0.5, 0.5],
    mask_radii: [0.35, 0.35],
    mask_feather: 0.35,
    luma_low: 0.35,
    luma_high: 0.95,
    mask_invert: false,
    auto_harmonize_oklab: 0.45,
    pyramid_blend_levels: 5,
  };
}

export const CreativeStudioModal: React.FC<CreativeStudioModalProps> = ({
  open,
  photos,
  initialSelectedIds,
  initialOpId,
  extraInitialPaths,
  defaultCodexImageModel = "gpt-6.3-astra",
  onCodexImageModelChange,
  onClose,
  onToast,
}) => {
  const [tier, setTier] = useState<StudioTier>("tier1");
  const [selectedOp, setSelectedOp] = useState<string>("grid");
  const [orderedPaths, setOrderedPaths] = useState<string[]>([]);
  const dialogRef = useAccessibleModal<HTMLDivElement>(open, onClose);

  // ── Tier 1 参数：grid / hstrip / vstrip / story / double_exposure ──
  const [rows, setRows] = useState(2);
  const [cols, setCols] = useState(2);
  const [gapPx, setGapPx] = useState(16);
  const [paddingPx, setPaddingPx] = useState(24);
  const [cornerRadius, setCornerRadius] = useState(12);
  const [fitMode, setFitMode] = useState<"cover" | "contain">("cover");
  const [background, setBackground] = useState("auto");

  const [storyLayout, setStoryLayout] = useState("polaroid");
  const [title, setTitle] = useState("ALBA DAWN EDITION");
  const [subtitle, setSubtitle] = useState("35MM · ALBA MORNING");
  const [showExifBar, setShowExifBar] = useState(true);
  const [harmonize, setHarmonize] = useState(0.28);
  const [watermark, setWatermark] = useState("");
  const [watermarkOpacity, setWatermarkOpacity] = useState(0.16);

  const [doubleMode, setDoubleMode] = useState("screen");
  const [strength, setStrength] = useState(0.85);
  const [silhouettePolarity, setSilhouettePolarity] = useState<"dark" | "light">("dark");
  const [silhouetteThreshold, setSilhouetteThreshold] = useState(0.28);
  const [backgroundLeak, setBackgroundLeak] = useState(0.06);

  // ── Tier 2 参数：freeform 多图层 + temporal ──
  const [freeformLayers, setFreeformLayers] = useState<Record<string, FreeformLayerRequestDto>>({});
  const [expandedLayerPath, setExpandedLayerPath] = useState<string | null>(null);
  const [direction, setDirection] = useState("left_to_right");
  const [alignFrames, setAlignFrames] = useState(true);
  const [trailDecay, setTrailDecay] = useState(0.96);
  const [sliceFeather, setSliceFeather] = useState(0.45);
  const [strobeThreshold, setStrobeThreshold] = useState(0.1);

  // ── Tier 3 参数：super_fusion / retarget ──
  const [alignMaxShiftPx, setAlignMaxShiftPx] = useState(8);
  const [structureGate, setStructureGate] = useState(0.45);
  const [colorHarmony, setColorHarmony] = useState(0.25);
  const [targetW, setTargetW] = useState(1600);
  const [targetH, setTargetH] = useState(900);

  // ── super_fusion 内嵌 Codex GPT 一键生图并融合 ──
  const [codexPrompt, setCodexPrompt] = useState("");
  const [codexModel, setCodexModel] = useState(defaultCodexImageModel);
  const [codexModels, setCodexModels] = useState<ExecutorModelDto[]>([]);
  const [codexCatalogLoaded, setCodexCatalogLoaded] = useState(false);
  const [codexAvailable, setCodexAvailable] = useState<boolean | null>(null);
  const [codexBusy, setCodexBusy] = useState(false);

  // ── Tier 4 参数：material_transfer / multi_style / best_moment / parallax ──
  const [materialMode, setMaterialMode] = useState<"texture" | "flare" | "combined">("combined");
  const [textureScaleSigma, setTextureScaleSigma] = useState(3.0);
  const [monochromeTexture, setMonochromeTexture] = useState(true);
  const [flareStrength, setFlareStrength] = useState(0.85);
  const [flareThreshold, setFlareThreshold] = useState(0.55);
  const [styleWeights, setStyleWeights] = useState<Record<string, number>>({});
  const [autoGrid, setAutoGrid] = useState<[number, number]>([2, 2]);
  const [numFrames, setNumFrames] = useState(8);
  const [parallaxPath, setParallaxPath] = useState<"sway" | "orbit" | "dolly">("orbit");
  const [maxDisparityPx, setMaxDisparityPx] = useState(14);
  const [focusPlaneDepth, setFocusPlaneDepth] = useState(0.45);

  // ── 3D 视差动态播放器状态 ──
  const [parallaxFrameIdx, setParallaxFrameIdx] = useState(0);
  const [parallaxPlaying, setParallaxPlaying] = useState(true);
  const [parallaxHovering, setParallaxHovering] = useState(false);

  const [outputDir, setOutputDir] = useState("");
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<ComputationalMergeResultDto | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // 外部打开指定算子时自动切换阶层与算子
  useEffect(() => {
    if (!open) return;
    if (initialOpId) {
      const target = OP_CARDS.find((c) => c.id === initialOpId);
      if (target) {
        setTier(target.tier);
        setSelectedOp(target.id);
      }
    }
  }, [open, initialOpId]);

  // 同步外部勾选的图库路径与外部传入的附加路径到有序素材池
  useEffect(() => {
    if (!open) return;
    const initPaths = photos
      .filter((p) => initialSelectedIds.includes(p.id) && p.filePath)
      .map((p) => p.filePath as string);
    const extras = (extraInitialPaths ?? []).filter((p) => typeof p === "string" && p.length > 0);
    const merged = [...initPaths, ...extras];
    if (merged.length > 0) {
      setOrderedPaths((prev) => Array.from(new Set([...prev, ...merged])));
    }
  }, [open, initialSelectedIds, extraInitialPaths, photos]);

  const codexImageModels = useMemo(
    () => filterCodexImageModels(codexModels),
    [codexModels],
  );
  const resolvedCodexImageModel = useMemo(
    () =>
      resolveCodexImageModel(
        codexModel || defaultCodexImageModel,
        codexImageModels,
        codexCatalogLoaded,
      ),
    [codexModel, defaultCodexImageModel, codexImageModels, codexCatalogLoaded],
  );
  const noCodexImageModelAvailable = codexCatalogLoaded && !resolvedCodexImageModel;
  const codexCatalogPending = albaBridge.isDesktop() && !codexCatalogLoaded;

  useEffect(() => {
    if (!open) return;
    const resolved = resolveCodexImageModel(
      defaultCodexImageModel,
      codexImageModels,
      codexCatalogLoaded,
    );
    setCodexModel(resolved ?? "");
  }, [open, defaultCodexImageModel, codexImageModels, codexCatalogLoaded]);

  // 选中 super_fusion 时自动检测本机 Codex 工具与支持生图的 GPT 模型
  useEffect(() => {
    if (!open || selectedOp !== "super_fusion" || !albaBridge.isDesktop()) return;
    let cancelled = false;
    setCodexCatalogLoaded(false);
    setCodexModel("");
    void albaBridge
      .detectLocalExecutors()
      .then((probes) => {
        if (cancelled) return;
        const codex = probes.find((p) => {
          const k = p.kind.trim().toLowerCase().replace(/[-\s]+/g, "_");
          return k === "codex" || k === "codex_cli";
        });
        setCodexAvailable(Boolean(codex?.available));
      })
      .catch(() => {
        if (!cancelled) setCodexAvailable(false);
      });
    void albaBridge
      .listExecutorModels("codex")
      .then((list) => {
        if (cancelled) return;
        setCodexModels(list);
        setCodexCatalogLoaded(true);
        const supported = filterCodexImageModels(list);
        const resolved = resolveCodexImageModel(defaultCodexImageModel, supported, true);
        setCodexModel(resolved ?? "");
      })
      .catch(() => {
        if (!cancelled) {
          setCodexModels([]);
          setCodexCatalogLoaded(true);
          setCodexModel("");
        }
      });
    return () => {
      cancelled = true;
    };
  }, [open, selectedOp, defaultCodexImageModel]);

  // 为 freeform 叠加层自动补全配置条目
  useEffect(() => {
    const overlays = orderedPaths.slice(1);
    if (overlays.length === 0) return;
    setFreeformLayers((prev) => {
      let changed = false;
      const next = { ...prev };
      overlays.forEach((p, i) => {
        if (!next[p]) {
          next[p] = makeDefaultLayer(p, i + 1);
          changed = true;
        }
      });
      return changed ? next : prev;
    });
  }, [orderedPaths]);

  // 3D 视差多帧自动循环播放（鼠标悬停时切为实时立体倾斜追踪）
  const parallaxFrames = useMemo(
    () => result?.frame_previews_data_urls ?? [],
    [result],
  );
  useEffect(() => {
    if (parallaxFrames.length <= 1 || !parallaxPlaying || parallaxHovering) return;
    const timer = window.setInterval(() => {
      setParallaxFrameIdx((i) => (i + 1) % parallaxFrames.length);
    }, 110);
    return () => window.clearInterval(timer);
  }, [parallaxFrames.length, parallaxPlaying, parallaxHovering]);

  if (!open) return null;

  const visibleCards = OP_CARDS.filter((c) => c.tier === tier);
  const activeCard = OP_CARDS.find((c) => c.id === selectedOp) ?? visibleCards[0];

  const getRoleBadge = (idx: number): string => {
    if (selectedOp === "super_fusion") return idx === 0 ? "图 1 · 高清原片" : "图 2 · AI 改图结果";
    if (selectedOp === "material_transfer") return idx === 0 ? "图 1 · 主图" : "图 2 · 材质/光斑素材";
    if (selectedOp === "multi_style") return idx === 0 ? "图 1 · 主图" : `参考图 #${idx}`;
    if (selectedOp === "freeform" || selectedOp === "double_exposure") {
      return idx === 0 ? "图 1 · 底图" : `图 ${idx + 1} · 叠加层`;
    }
    return idx === 0 ? "图 1 · 主图" : `图 ${idx + 1}`;
  };

  const handlePickMediaFiles = async () => {
    if (!albaBridge.isDesktop()) {
      onToast("请在桌面端 Alba 中选择相机原片或常见图片文件");
      return;
    }
    try {
      const files = await albaBridge.pickMediaFiles();
      if (files.length > 0) {
        setOrderedPaths((prev) => Array.from(new Set([...prev, ...files])));
      }
    } catch {
      // 用户取消
    }
  };

  const toggleLibraryPath = (path: string) => {
    setOrderedPaths((prev) =>
      prev.includes(path) ? prev.filter((p) => p !== path) : [...prev, path],
    );
  };

  const movePath = (idx: number, delta: -1 | 1) => {
    setOrderedPaths((prev) => {
      const target = idx + delta;
      if (target < 0 || target >= prev.length) return prev;
      const next = [...prev];
      const [item] = next.splice(idx, 1);
      next.splice(target, 0, item);
      return next;
    });
  };

  const removePath = (path: string) => {
    setOrderedPaths((prev) => prev.filter((p) => p !== path));
  };

  const updateLayer = (path: string, patch: Partial<FreeformLayerRequestDto>) => {
    setFreeformLayers((prev) => ({
      ...prev,
      [path]: { ...(prev[path] ?? makeDefaultLayer(path, 1)), ...patch },
    }));
  };

  const handlePickOutputDir = async () => {
    if (!albaBridge.isDesktop()) return;
    try {
      const dir = await albaBridge.pickExportFolder();
      if (dir) setOutputDir(dir);
    } catch {
      // 忽略
    }
  };

  const handleRunCodexSuperFusion = async () => {
    setErrorMsg(null);
    if (!albaBridge.isDesktop()) {
      setErrorMsg("当前为网页预览模式，请在桌面端 Alba 中使用 Codex GPT 生成改图。");
      return;
    }
    const prompt = codexPrompt.trim();
    if (!prompt) {
      setErrorMsg("请先输入想要生成的改图创意描述。");
      return;
    }
    if (orderedPaths.length === 0) {
      setErrorMsg("请先在上方选择「图 1 · 高清原片」。");
      return;
    }
    if (!codexCatalogLoaded) {
      setErrorMsg("正在检测本机 Codex 模型列表，请稍候片刻再试。");
      return;
    }
    const targetModel = resolveCodexImageModel(
      codexModel || defaultCodexImageModel,
      codexImageModels,
      codexCatalogLoaded,
    );
    if (!targetModel) {
      setErrorMsg("当前目录中未找到支持生图的 GPT 模型");
      return;
    }
    setCodexBusy(true);
    setResult(null);
    try {
      const res = await albaBridge.runCodexImageGenerate({
        filePath: orderedPaths[0],
        prompt,
        model: targetModel,
        superFuseWithOriginal: true,
        fusionDetailStrength: strength,
        outputDir: outputDir || undefined,
      });
      setResult({
        output_path: res.final_path,
        preview_data_url: res.preview_data_url,
        width: res.final_width,
        height: res.final_height,
        elapsed_ms: res.elapsed_ms,
        summary: res.fused_with_original
          ? `Codex GPT 已生成并融合原片超清细节（${res.model_used} · ${res.final_width}×${res.final_height}）`
          : `Codex GPT 已完成创意改图（${res.model_used} · ${res.final_width}×${res.final_height}）`,
      });
      setOrderedPaths((prev) => {
        const nextAdded = res.generated_path || res.final_path;
        if (!nextAdded || prev.includes(nextAdded)) return prev;
        return [...prev, nextAdded];
      });
      onToast(
        res.fused_with_original
          ? `生成并融合原片超清细节完成（${Math.round(res.elapsed_ms)} ms）`
          : `Codex GPT 改图完成（${Math.round(res.elapsed_ms)} ms）`,
      );
    } catch (err) {
      setErrorMsg(String(err));
    } finally {
      setCodexBusy(false);
    }
  };

  const handleRun = async () => {
    setErrorMsg(null);
    setResult(null);
    setParallaxFrameIdx(0);
    if (!albaBridge.isDesktop()) {
      setErrorMsg("当前为网页预览模式，请在桌面端 Alba 中使用拼图与多图合成功能。");
      return;
    }
    if (orderedPaths.length < activeCard.minFiles) {
      setErrorMsg(
        `「${activeCard.label}」至少需要 ${activeCard.minFiles} 张照片（当前已选 ${orderedPaths.length} 张），请点击上方「添加照片」。`,
      );
      return;
    }
    setBusy(true);
    try {
      let res: ComputationalMergeResultDto;
      if (selectedOp === "hdr") {
        res = await albaBridge.mergeHdr(orderedPaths, outputDir || undefined);
      } else if (selectedOp === "pano") {
        res = await albaBridge.stitchPanorama(orderedPaths, outputDir || undefined);
      } else if (selectedOp === "stack") {
        res = await albaBridge.stackDenoise(orderedPaths, outputDir || undefined);
      } else {
        const mode =
          selectedOp === "story"
            ? storyLayout
            : selectedOp === "double_exposure"
              ? doubleMode
              : selectedOp === "material_transfer"
                ? materialMode
                : activeCard.modeDefault;

        const overlayPaths = orderedPaths.slice(1);
        const layers =
          selectedOp === "freeform"
            ? overlayPaths.map((p, i) => ({
                ...(freeformLayers[p] ?? makeDefaultLayer(p, i + 1)),
                path: p,
              }))
            : undefined;
        const weights =
          selectedOp === "multi_style"
            ? overlayPaths.map((p) => styleWeights[p] ?? 1.0)
            : undefined;

        res = await albaBridge.hyperCompose({
          operation: selectedOp,
          filePaths: orderedPaths,
          outputDir: outputDir || undefined,
          mode,
          rows,
          cols,
          gapPx,
          paddingPx,
          cornerRadiusPx: cornerRadius,
          fitMode,
          background,
          title,
          subtitle,
          showExifBar,
          watermark: watermark.trim() || undefined,
          watermarkOpacity,
          harmonize,
          strength,
          silhouettePolarity,
          silhouetteThreshold,
          backgroundLeak,
          layers,
          direction,
          alignFrames,
          trailDecay,
          sliceFeather,
          strobeThreshold,
          alignMaxShiftPx,
          structureGate,
          colorHarmony,
          textureScaleSigma,
          monochromeTexture,
          flareStrength,
          flareThreshold,
          weights,
          autoGrid,
          targetWidth: targetW,
          targetHeight: targetH,
          numFrames,
          parallaxPath,
          maxDisparityPx,
          focusPlaneDepth,
        });
      }
      setResult(res);
      setParallaxPlaying(true);
      onToast(`${activeCard.label}完成（${res.elapsed_ms.toFixed(0)} ms）`);
    } catch (err) {
      setErrorMsg(String(err));
    } finally {
      setBusy(false);
    }
  };

  const overlayPaths = orderedPaths.slice(1);

  return (
    <div
      className="alba-modal-backdrop fixed inset-0 z-50 flex items-center justify-center p-4"
      onClick={onClose}
      data-testid="creative-studio-modal"
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="creative-studio-modal-title"
        tabIndex={-1}
        onClick={(e) => e.stopPropagation()}
        className="alba-modal-surface flex max-h-[90vh] w-full max-w-[1000px] flex-col overflow-hidden rounded-2xl outline-none"
        style={{
          color: "var(--alba-text)",
        }}
      >
        {/* 顶栏 */}
        <div
          className="flex items-center justify-between border-b px-5 py-3"
          style={{ borderColor: "var(--alba-border)" }}
        >
          <div className="flex items-center gap-2">
            <Layers size={16} style={{ color: "var(--alba-accent)" }} />
            <div>
              <h2 id="creative-studio-modal-title" className="m-0 text-[13px] font-semibold">
                拼图与多图合成
              </h2>
              <p className="m-0 text-[10px]" style={{ color: "var(--alba-muted)" }}>
                支持相机原片与常见图片混合编排，独立图层调整，所有操作均不改动原片
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-full p-1 hover:opacity-80"
            style={{ color: "var(--alba-muted)" }}
          >
            <X size={16} />
          </button>
        </div>

        {/* 4 阶液态透镜分页 */}
        <div
          className="flex items-center overflow-x-auto border-b px-5 py-2"
          style={{ background: "var(--alba-surface)", borderColor: "var(--alba-border)" }}
        >
          <AlbaGlassTabs<StudioTier>
            aria-label="拼图与合成分类"
            size="sm"
            value={tier}
            onValueChange={(nextTier) => {
              setTier(nextTier);
              const first = OP_CARDS.find((c) => c.tier === nextTier);
              if (first) setSelectedOp(first.id);
            }}
            options={[
              { value: "tier1", label: "日常拼图", icon: <Grid /> },
              { value: "tier2", label: "专业合成", icon: <Layers /> },
              { value: "tier3", label: "超清重塑", icon: <Sparkles /> },
              { value: "tier4", label: "创意特效", icon: <Wand2 /> },
            ]}
          />
        </div>

        {/* 主体 */}
        <div className="grid min-h-0 flex-1 grid-cols-[255px_1fr] overflow-hidden">
          {/* 左列：算子卡片 */}
          <div
            className="space-y-1.5 overflow-y-auto border-r p-3"
            style={{ borderColor: "var(--alba-border)" }}
          >
            {visibleCards.map((c) => {
              const active = selectedOp === c.id;
              return (
                <button
                  key={c.id}
                  type="button"
                  data-testid={`studio-op-${c.id}`}
                  onClick={() => setSelectedOp(c.id)}
                  className="w-full rounded-lg border p-2.5 text-left transition-colors"
                  style={{
                    background: active ? "var(--alba-accent-soft)" : "var(--alba-surface)",
                    borderColor: active ? "var(--alba-accent)" : "var(--alba-border)",
                  }}
                >
                  <div className="flex items-center justify-between">
                    <span className="text-[11px] font-semibold">{c.label}</span>
                    <span className="font-mono text-[9px]" style={{ color: "var(--alba-subtle)" }}>
                      ≥{c.minFiles}图
                    </span>
                  </div>
                  <p className="mt-0.5 mb-0 text-[10px] leading-snug" style={{ color: "var(--alba-muted)" }}>
                    {c.desc}
                  </p>
                </button>
              );
            })}
          </div>

          {/* 右列：素材池（可调序/删项/角色标）+ 专属精细参数 + 结果与 3D 视差交互播放 */}
          <div className="flex flex-col gap-3 overflow-y-auto p-4 text-[11px]">
            {/* 1. 混合有序素材池 */}
            <div
              className="rounded-xl border p-3"
              style={{ background: "var(--alba-surface)", borderColor: "var(--alba-border)" }}
            >
              <div className="mb-2 flex items-center justify-between">
                <span className="font-semibold">
                  已选照片（{orderedPaths.length} 张 · 最少需 {activeCard.minFiles} 张）
                </span>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    data-testid="studio-pick-media-btn"
                    onClick={handlePickMediaFiles}
                    className="flex items-center gap-1 rounded border px-2 py-1 text-[10px] font-medium"
                    style={{
                      background: "var(--alba-accent-soft)",
                      borderColor: "var(--alba-accent)",
                      color: "var(--alba-accent)",
                    }}
                  >
                    <ImagePlus size={11} />
                    添加照片
                  </button>
                  {orderedPaths.length > 0 && (
                    <button
                      type="button"
                      onClick={() => setOrderedPaths([])}
                      className="rounded border px-2 py-1 text-[10px]"
                      style={{ borderColor: "var(--alba-border)", color: "var(--alba-muted)" }}
                    >
                      清空
                    </button>
                  )}
                </div>
              </div>

              {/* 从图库快选 */}
              {photos.some((p) => p.filePath) && (
                <div className="mb-2 flex flex-wrap gap-1">
                  {photos
                    .filter((p) => p.filePath && !p.trashedAt)
                    .slice(0, 12)
                    .map((p) => {
                      const fp = p.filePath as string;
                      const picked = orderedPaths.includes(fp);
                      return (
                        <button
                          key={p.id}
                          type="button"
                          onClick={() => toggleLibraryPath(fp)}
                          className="rounded border px-2 py-0.5 font-mono text-[10px]"
                          style={{
                            background: picked ? "var(--alba-accent-soft)" : "var(--alba-panel)",
                            borderColor: picked ? "var(--alba-accent)" : "var(--alba-border)",
                            color: picked ? "var(--alba-accent)" : "var(--alba-muted)",
                          }}
                        >
                          {picked ? "✓ " : "+ "}
                          {p.filename}
                        </button>
                      );
                    })}
                </div>
              )}

              {orderedPaths.length > 0 ? (
                <div className="max-h-28 space-y-1 overflow-y-auto">
                  {orderedPaths.map((p, i) => (
                    <div
                      key={p}
                      className="flex items-center justify-between gap-2 rounded border px-2 py-1 text-[10px]"
                      style={{ background: "var(--alba-panel)", borderColor: "var(--alba-border)" }}
                    >
                      <div className="flex min-w-0 items-center gap-1.5">
                        <span
                          className="shrink-0 rounded px-1.5 py-0.5 text-[9px] font-semibold"
                          style={{
                            background: i === 0 ? "var(--alba-accent-soft)" : "var(--alba-surface)",
                            color: i === 0 ? "var(--alba-accent)" : "var(--alba-muted)",
                          }}
                        >
                          {getRoleBadge(i)}
                        </span>
                        <span className="truncate font-mono" title={p}>
                          {p.split(/[\\/]/).pop()}
                        </span>
                      </div>
                      <div className="flex shrink-0 items-center gap-0.5">
                        <button
                          type="button"
                          disabled={i === 0}
                          onClick={() => movePath(i, -1)}
                          title="上移"
                          className="rounded p-0.5 disabled:opacity-30"
                          style={{ color: "var(--alba-muted)" }}
                        >
                          <ArrowUp size={11} />
                        </button>
                        <button
                          type="button"
                          disabled={i === orderedPaths.length - 1}
                          onClick={() => movePath(i, 1)}
                          title="下移"
                          className="rounded p-0.5 disabled:opacity-30"
                          style={{ color: "var(--alba-muted)" }}
                        >
                          <ArrowDown size={11} />
                        </button>
                        <button
                          type="button"
                          onClick={() => removePath(p)}
                          title="移除"
                          className="rounded p-0.5 hover:opacity-80"
                          style={{ color: "var(--alba-danger)" }}
                        >
                          <Trash2 size={11} />
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="text-[10px]" style={{ color: "var(--alba-subtle)" }}>
                  支持混合选择相机原片与常见图片，可随时上移或下移调整底图与叠加顺序。
                </div>
              )}
            </div>

            {/* 2. 全算子专属精细参数区 */}
            <div
              className="space-y-3 rounded-xl border p-3"
              style={{ background: "var(--alba-surface)", borderColor: "var(--alba-border)" }}
            >
              {/* grid / hstrip / vstrip */}
              {["grid", "hstrip", "vstrip"].includes(selectedOp) && (
                <div className="space-y-2.5">
                  {selectedOp === "grid" && (
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-1">
                        <span className="text-[10px]" style={{ color: "var(--alba-muted)" }}>快捷网格：</span>
                        {[
                          { label: "2×2", r: 2, c: 2 },
                          { label: "3×3 九宫格", r: 3, c: 3 },
                          { label: "1×3", r: 1, c: 3 },
                          { label: "3×1", r: 3, c: 1 },
                        ].map((pr) => (
                          <button
                            key={pr.label}
                            type="button"
                            onClick={() => {
                              setRows(pr.r);
                              setCols(pr.c);
                            }}
                            className="rounded border px-2 py-0.5 text-[10px]"
                            style={{
                              background: rows === pr.r && cols === pr.c ? "var(--alba-accent-soft)" : "var(--alba-panel)",
                              borderColor: rows === pr.r && cols === pr.c ? "var(--alba-accent)" : "var(--alba-border)",
                              color: rows === pr.r && cols === pr.c ? "var(--alba-accent)" : "var(--alba-muted)",
                            }}
                          >
                            {pr.label}
                          </button>
                        ))}
                      </div>
                      <div className="flex items-center gap-1 text-[10px]">
                        <input type="number" min={1} max={6} value={rows} onChange={(e) => setRows(Number(e.target.value) || 2)} className="w-12 rounded border px-1.5 py-0.5 font-mono" style={{ background: "var(--alba-panel)", borderColor: "var(--alba-border)" }} />
                        <span>×</span>
                        <input type="number" min={1} max={6} value={cols} onChange={(e) => setCols(Number(e.target.value) || 2)} className="w-12 rounded border px-1.5 py-0.5 font-mono" style={{ background: "var(--alba-panel)", borderColor: "var(--alba-border)" }} />
                      </div>
                    </div>
                  )}

                  <div className="grid grid-cols-3 gap-2.5 text-[10px]">
                    <label className="flex flex-col gap-0.5">
                      <span>图格间距 ({gapPx}px)</span>
                      <input type="range" min={0} max={80} value={gapPx} onChange={(e) => setGapPx(Number(e.target.value))} />
                    </label>
                    <label className="flex flex-col gap-0.5">
                      <span>外留白 ({paddingPx}px)</span>
                      <input type="range" min={0} max={120} value={paddingPx} onChange={(e) => setPaddingPx(Number(e.target.value))} />
                    </label>
                    <label className="flex flex-col gap-0.5">
                      <span>圆角半径 ({cornerRadius}px)</span>
                      <input type="range" min={0} max={64} value={cornerRadius} onChange={(e) => setCornerRadius(Number(e.target.value))} />
                    </label>
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-2 text-[10px]">
                    <div className="flex items-center gap-1">
                      <span style={{ color: "var(--alba-muted)" }}>适配：</span>
                      {(
                        [
                          { id: "cover", label: "裁满画格" },
                          { id: "contain", label: "完整显示" },
                        ] as const
                      ).map((m) => (
                        <button
                          key={m.id}
                          type="button"
                          onClick={() => setFitMode(m.id)}
                          className="rounded border px-2 py-0.5"
                          style={{
                            background: fitMode === m.id ? "var(--alba-accent-soft)" : "var(--alba-panel)",
                            borderColor: fitMode === m.id ? "var(--alba-accent)" : "var(--alba-border)",
                            color: fitMode === m.id ? "var(--alba-accent)" : "var(--alba-muted)",
                          }}
                        >
                          {m.label}
                        </button>
                      ))}
                    </div>
                    <div className="flex items-center gap-1.5">
                      <span style={{ color: "var(--alba-muted)" }}>画布底色：</span>
                      {BG_SWATCHES.map((sw) => (
                        <button
                          key={sw.id}
                          type="button"
                          onClick={() => setBackground(sw.id)}
                          title={sw.label}
                          className="flex items-center gap-1 rounded border px-1.5 py-0.5 text-[9px]"
                          style={{
                            borderColor: background === sw.id ? "var(--alba-accent)" : "var(--alba-border)",
                            background: background === sw.id ? "var(--alba-accent-soft)" : "var(--alba-panel)",
                          }}
                        >
                          <span className="h-2.5 w-2.5 rounded-full border border-black/30" style={{ background: sw.color }} />
                          {sw.label}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              )}

              {/* story */}
              {selectedOp === "story" && (
                <div className="grid grid-cols-2 gap-2.5 text-[10px]">
                  <label className="flex flex-col gap-1">
                    <span style={{ color: "var(--alba-muted)" }}>画廊版式</span>
                    <select value={storyLayout} onChange={(e) => setStoryLayout(e.target.value)} className="rounded border px-2 py-1" style={{ background: "var(--alba-panel)", borderColor: "var(--alba-border)" }}>
                      <option value="polaroid">拍立得 / 哈苏相机铭牌框</option>
                      <option value="triptych">电影宽银幕三联画</option>
                      <option value="editorial">自适应杂志网格</option>
                      <option value="hero">主图 + 侧边叙事条</option>
                    </select>
                  </label>
                  <label className="flex items-center justify-between rounded border px-2.5 py-1" style={{ background: "var(--alba-panel)", borderColor: "var(--alba-border)" }}>
                    <span>自动显示拍摄参数铭牌</span>
                    <input type="checkbox" checked={showExifBar} onChange={(e) => setShowExifBar(e.target.checked)} />
                  </label>
                  <label className="flex flex-col gap-1">
                    <span style={{ color: "var(--alba-muted)" }}>主标题</span>
                    <input type="text" value={title} onChange={(e) => setTitle(e.target.value)} className="rounded border px-2 py-1 font-mono" style={{ background: "var(--alba-panel)", borderColor: "var(--alba-border)" }} />
                  </label>
                  <label className="flex flex-col gap-1">
                    <span style={{ color: "var(--alba-muted)" }}>副标题</span>
                    <input type="text" value={subtitle} onChange={(e) => setSubtitle(e.target.value)} className="rounded border px-2 py-1 font-mono" style={{ background: "var(--alba-panel)", borderColor: "var(--alba-border)" }} />
                  </label>
                  <label className="flex flex-col gap-0.5">
                    <span>跨图色调和谐度 ({Math.round(harmonize * 100)}%)</span>
                    <input type="range" min={0} max={1} step={0.04} value={harmonize} onChange={(e) => setHarmonize(Number(e.target.value))} />
                  </label>
                  <label className="flex flex-col gap-0.5">
                    <span>水印透明度 ({Math.round(watermarkOpacity * 100)}%)</span>
                    <input type="range" min={0.04} max={0.6} step={0.02} value={watermarkOpacity} onChange={(e) => setWatermarkOpacity(Number(e.target.value))} />
                  </label>
                  <label className="col-span-2 flex flex-col gap-1">
                    <span style={{ color: "var(--alba-muted)" }}>可选斜纹版权水印（留空关闭）</span>
                    <input type="text" value={watermark} onChange={(e) => setWatermark(e.target.value)} placeholder="例如：ALBA PHOTOGRAPHY © 2026" className="rounded border px-2 py-1 font-mono" style={{ background: "var(--alba-panel)", borderColor: "var(--alba-border)" }} />
                  </label>
                  <div className="col-span-2 flex flex-wrap items-center gap-1.5">
                    <span style={{ color: "var(--alba-muted)" }}>画框背景主题：</span>
                    {BG_SWATCHES.map((sw) => (
                      <button
                        key={sw.id}
                        type="button"
                        onClick={() => setBackground(sw.id)}
                        className="flex items-center gap-1 rounded border px-1.5 py-0.5 text-[9px]"
                        style={{
                          borderColor: background === sw.id ? "var(--alba-accent)" : "var(--alba-border)",
                          background: background === sw.id ? "var(--alba-accent-soft)" : "var(--alba-panel)",
                        }}
                      >
                        <span className="h-2.5 w-2.5 rounded-full border border-black/30" style={{ background: sw.color }} />
                        {sw.label}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {/* double_exposure */}
              {selectedOp === "double_exposure" && (
                <div className="grid grid-cols-2 gap-2.5 text-[10px]">
                  <label className="flex flex-col gap-1">
                    <span>双重曝光混合模式</span>
                    <select value={doubleMode} onChange={(e) => setDoubleMode(e.target.value)} className="rounded border px-2 py-1" style={{ background: "var(--alba-panel)", borderColor: "var(--alba-border)" }}>
                      <option value="screen">滤色</option>
                      <option value="silhouette">人像剪影</option>
                      <option value="softlight">柔光融合</option>
                      <option value="lighten">高光变亮</option>
                    </select>
                  </label>
                  <label className="flex flex-col gap-1">
                    <span style={{ color: "var(--alba-muted)" }}>剪影极性</span>
                    <div className="grid grid-cols-2 gap-1">
                      {(
                        [
                          { id: "dark", label: "暗主体剪影" },
                          { id: "light", label: "亮主体剪影" },
                        ] as const
                      ).map((pol) => (
                        <button
                          key={pol.id}
                          type="button"
                          onClick={() => setSilhouettePolarity(pol.id)}
                          className="rounded border py-1"
                          style={{
                            background: silhouettePolarity === pol.id ? "var(--alba-accent-soft)" : "var(--alba-panel)",
                            borderColor: silhouettePolarity === pol.id ? "var(--alba-accent)" : "var(--alba-border)",
                            color: silhouettePolarity === pol.id ? "var(--alba-accent)" : "var(--alba-muted)",
                          }}
                        >
                          {pol.label}
                        </button>
                      ))}
                    </div>
                  </label>
                  <label className="flex flex-col gap-0.5">
                    <span>副图叠影权重 ({Math.round(strength * 100)}%)</span>
                    <input type="range" min={0.1} max={1} step={0.05} value={strength} onChange={(e) => setStrength(Number(e.target.value))} />
                  </label>
                  <label className="flex flex-col gap-0.5">
                    <span>剪影亮度门限 ({silhouetteThreshold.toFixed(2)})</span>
                    <input type="range" min={0.05} max={0.85} step={0.02} value={silhouetteThreshold} onChange={(e) => setSilhouetteThreshold(Number(e.target.value))} />
                  </label>
                  <label className="flex flex-col gap-0.5">
                    <span>外部余韵渗出 ({Math.round(backgroundLeak * 100)}%)</span>
                    <input type="range" min={0} max={0.4} step={0.02} value={backgroundLeak} onChange={(e) => setBackgroundLeak(Number(e.target.value))} />
                  </label>
                  <label className="flex flex-col gap-0.5">
                    <span>色调自动调和 ({Math.round(harmonize * 100)}%)</span>
                    <input type="range" min={0} max={1} step={0.05} value={harmonize} onChange={(e) => setHarmonize(Number(e.target.value))} />
                  </label>
                </div>
              )}

              {/* freeform 独立多图层配置器 */}
              {selectedOp === "freeform" && (
                <div className="space-y-2 text-[10px]" data-testid="freeform-layer-configurator">
                  <div className="font-semibold">
                    多图层调整（图 1 为底图，下方为 {overlayPaths.length} 个可展开叠加层）
                  </div>
                  {overlayPaths.length === 0 ? (
                    <div style={{ color: "var(--alba-muted)" }}>
                      添加至少 2 张图片后，可在这里为每张叠加图单独调整位置、缩放、旋转、混合模式、选区与边缘融合柔和度。
                    </div>
                  ) : (
                    overlayPaths.map((p, idx) => {
                      const lay = freeformLayers[p] ?? makeDefaultLayer(p, idx + 1);
                      const isExp = expandedLayerPath === p || (expandedLayerPath === null && idx === 0);
                      return (
                        <div key={p} className="rounded-lg border" style={{ background: "var(--alba-panel)", borderColor: "var(--alba-border)" }}>
                          <button
                            type="button"
                            onClick={() => setExpandedLayerPath(isExp ? "" : p)}
                            className="flex w-full items-center justify-between px-2.5 py-1.5 text-left"
                          >
                            <span className="flex items-center gap-1.5 font-medium">
                              {isExp ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
                              图层 #{idx + 2} · {lay.name}
                            </span>
                              <span className="text-[9px]" style={{ color: "var(--alba-accent)" }}>
                                {lay.blend_mode === "normal"
                                  ? "正常"
                                  : lay.blend_mode === "screen"
                                    ? "滤色"
                                    : lay.blend_mode === "multiply"
                                      ? "正片叠底"
                                      : lay.blend_mode === "soft_light"
                                        ? "柔光"
                                        : "线性减淡"}{" "}
                                ·{" "}
                                {lay.mask_kind === "full"
                                  ? "全图"
                                  : lay.mask_kind === "linear"
                                    ? "线性渐变"
                                    : lay.mask_kind === "radial"
                                      ? "圆形渐变"
                                      : "按亮度选区"}{" "}
                                · {lay.pyramid_blend_levels} 级
                              </span>
                          </button>
                          {isExp && (
                            <div className="grid grid-cols-3 gap-2 border-t p-2.5" style={{ borderColor: "var(--alba-border)" }}>
                              <label className="flex flex-col">
                                <span>中心 X ({lay.center[0].toFixed(2)})</span>
                                <input type="range" min={0} max={1} step={0.02} value={lay.center[0]} onChange={(e) => updateLayer(p, { center: [Number(e.target.value), lay.center[1]] })} />
                              </label>
                              <label className="flex flex-col">
                                <span>中心 Y ({lay.center[1].toFixed(2)})</span>
                                <input type="range" min={0} max={1} step={0.02} value={lay.center[1]} onChange={(e) => updateLayer(p, { center: [lay.center[0], Number(e.target.value)] })} />
                              </label>
                              <label className="flex flex-col">
                                <span>统一缩放 ({lay.scale[0].toFixed(2)}×)</span>
                                <input type="range" min={0.2} max={2.0} step={0.05} value={lay.scale[0]} onChange={(e) => { const s = Number(e.target.value); updateLayer(p, { scale: [s, s] }); }} />
                              </label>
                              <label className="flex flex-col">
                                <span>旋转 ({lay.rotation_deg}°)</span>
                                <input type="range" min={-180} max={180} value={lay.rotation_deg} onChange={(e) => updateLayer(p, { rotation_deg: Number(e.target.value) })} />
                              </label>
                              <label className="flex flex-col">
                                <span>不透明度 ({Math.round(lay.opacity * 100)}%)</span>
                                <input type="range" min={0.05} max={1} step={0.05} value={lay.opacity} onChange={(e) => updateLayer(p, { opacity: Number(e.target.value) })} />
                              </label>
                              <label className="flex flex-col">
                                <span>融合过渡层级 ({lay.pyramid_blend_levels})</span>
                                <input type="range" min={2} max={8} value={lay.pyramid_blend_levels} onChange={(e) => updateLayer(p, { pyramid_blend_levels: Number(e.target.value) })} />
                              </label>
                              <label className="flex flex-col gap-0.5">
                                <span>混合模式</span>
                                <select value={lay.blend_mode} onChange={(e) => updateLayer(p, { blend_mode: e.target.value as FreeformLayerRequestDto["blend_mode"] })} className="rounded border px-1.5 py-0.5" style={{ background: "var(--alba-surface)", borderColor: "var(--alba-border)" }}>
                                  <option value="normal">正常</option>
                                  <option value="screen">滤色</option>
                                  <option value="multiply">正片叠底</option>
                                  <option value="soft_light">柔光</option>
                                  <option value="linear_dodge">线性减淡</option>
                                </select>
                              </label>
                              <label className="flex flex-col gap-0.5">
                                <span>选区类型</span>
                                <select value={lay.mask_kind} onChange={(e) => updateLayer(p, { mask_kind: e.target.value as FreeformLayerRequestDto["mask_kind"] })} className="rounded border px-1.5 py-0.5" style={{ background: "var(--alba-surface)", borderColor: "var(--alba-border)" }}>
                                  <option value="full">全图</option>
                                  <option value="linear">线性渐变</option>
                                  <option value="radial">圆形渐变</option>
                                  <option value="luma">按亮度选区</option>
                                </select>
                              </label>
                              <label className="flex flex-col justify-between">
                                <span>光线与色调匹配 ({Math.round(lay.auto_harmonize_oklab * 100)}%)</span>
                                <input type="range" min={0} max={1} step={0.05} value={lay.auto_harmonize_oklab} onChange={(e) => updateLayer(p, { auto_harmonize_oklab: Number(e.target.value) })} />
                                <label className="mt-0.5 flex items-center gap-1">
                                  <input type="checkbox" checked={lay.mask_invert} onChange={(e) => updateLayer(p, { mask_invert: e.target.checked })} />
                                  反选蒙版
                                </label>
                              </label>
                            </div>
                          )}
                        </div>
                      );
                    })
                  )}
                </div>
              )}

              {/* time_slice / star_trails / nd1000 / strobe */}
              {["time_slice", "star_trails", "nd1000", "strobe"].includes(selectedOp) && (
                <div className="grid grid-cols-2 gap-2.5 text-[10px]">
                  {selectedOp === "time_slice" && (
                    <>
                      <label className="flex flex-col gap-1">
                        <span style={{ color: "var(--alba-muted)" }}>切片方向（6 向）</span>
                        <select value={direction} onChange={(e) => setDirection(e.target.value)} className="rounded border px-2 py-1" style={{ background: "var(--alba-panel)", borderColor: "var(--alba-border)" }}>
                          <option value="left_to_right">从左到右</option>
                          <option value="right_to_left">从右到左</option>
                          <option value="top_to_bottom">从上到下</option>
                          <option value="bottom_to_top">从下到上</option>
                          <option value="diagonal">对角斜切</option>
                          <option value="radial">圆形波纹</option>
                        </select>
                      </label>
                      <label className="flex flex-col gap-0.5">
                        <span>切片羽化宽度 ({Math.round(sliceFeather * 100)}%)</span>
                        <input type="range" min={0.05} max={1} step={0.05} value={sliceFeather} onChange={(e) => setSliceFeather(Number(e.target.value))} />
                      </label>
                    </>
                  )}
                  {selectedOp === "star_trails" && (
                    <label className="flex flex-col gap-0.5">
                      <span>星轨彗星衰减 ({trailDecay.toFixed(2)})</span>
                      <input type="range" min={0.75} max={1.0} step={0.01} value={trailDecay} onChange={(e) => setTrailDecay(Number(e.target.value))} />
                    </label>
                  )}
                  {selectedOp === "strobe" && (
                    <label className="flex flex-col gap-0.5">
                      <span>频闪运动提取阈值 ({strobeThreshold.toFixed(2)})</span>
                      <input type="range" min={0.02} max={0.45} step={0.02} value={strobeThreshold} onChange={(e) => setStrobeThreshold(Number(e.target.value))} />
                    </label>
                  )}
                  <label className="flex items-center justify-between rounded border px-2.5 py-1.5" style={{ background: "var(--alba-panel)", borderColor: "var(--alba-border)" }}>
                    <span>手持拍摄帧间自动对齐</span>
                    <input type="checkbox" checked={alignFrames} onChange={(e) => setAlignFrames(e.target.checked)} />
                  </label>
                </div>
              )}

              {/* super_fusion */}
              {selectedOp === "super_fusion" && (
                <div className="space-y-3 text-[10px]">
                  <div className="grid grid-cols-2 gap-2.5">
                    <label className="flex flex-col gap-0.5">
                      <span>最大对齐搜索范围 ({alignMaxShiftPx} px)</span>
                      <input type="range" min={2} max={32} value={alignMaxShiftPx} onChange={(e) => setAlignMaxShiftPx(Number(e.target.value))} />
                    </label>
                    <label className="flex flex-col gap-0.5">
                      <span>细节还原强度 ({Math.round(strength * 100)}%)</span>
                      <input type="range" min={0.1} max={1.2} step={0.05} value={strength} onChange={(e) => setStrength(Number(e.target.value))} />
                    </label>
                    <label className="flex flex-col gap-0.5">
                      <span>结构匹配严格度 ({structureGate.toFixed(2)})</span>
                      <input type="range" min={0.1} max={0.95} step={0.05} value={structureGate} onChange={(e) => setStructureGate(Number(e.target.value))} />
                    </label>
                    <label className="flex flex-col gap-0.5">
                      <span>色调融合度 ({Math.round(colorHarmony * 100)}%)</span>
                      <input type="range" min={0} max={1} step={0.05} value={colorHarmony} onChange={(e) => setColorHarmony(Number(e.target.value))} />
                    </label>
                  </div>

                  {/* 直接用 Codex GPT 生成改图并自动融合原片超清细节 */}
                  <div
                    data-testid="studio-codex-card"
                    className="space-y-2 rounded-lg border p-2.5"
                    style={{
                      background: "var(--alba-panel)",
                      borderColor: "var(--alba-accent)",
                    }}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-1.5">
                      <span className="flex items-center gap-1.5 text-[11px] font-semibold">
                        <Wand2 size={12} style={{ color: "var(--alba-accent)" }} />
                        直接用 Codex GPT 生成改图
                      </span>
                      <span
                        data-testid="studio-codex-status-badge"
                        className="rounded-full px-2 py-0.5 text-[9px] font-medium"
                        style={{
                          background: noCodexImageModelAvailable
                            ? "rgba(226,180,120,0.16)"
                            : codexAvailable && !codexCatalogPending
                              ? "rgba(104,199,138,0.16)"
                              : "var(--alba-surface)",
                          color: noCodexImageModelAvailable
                            ? "var(--alba-accent)"
                            : codexAvailable && !codexCatalogPending
                              ? "#68c78a"
                              : "var(--alba-muted)",
                        }}
                      >
                        {noCodexImageModelAvailable
                          ? "当前目录中未找到支持生图的 GPT 模型"
                          : codexAvailable === null
                            ? "正在检测 Codex 工具…"
                            : !codexAvailable
                              ? "未检测到 Codex 工具"
                              : codexCatalogPending
                                ? "正在检测本机 Codex 模型…"
                                : "Codex 已就绪 · 支持 GPT 原生生图"}
                      </span>
                    </div>
                    <p className="m-0 text-[10px]" style={{ color: "var(--alba-muted)" }}>
                      无需先手动导出第 2 张图：选中「图 1 · 高清原片」后直接描述改图想法，一步生成并自动保留原片超清细节（你仍可手动添加第 2 张图）。
                    </p>
                    <textarea
                      data-testid="studio-codex-prompt"
                      rows={2}
                      value={codexPrompt}
                      onChange={(e) => setCodexPrompt(e.target.value)}
                      placeholder="例如：把天空换成落日晚霞，前景雪山保持不变"
                      className="w-full resize-none rounded border px-2 py-1.5 text-[11px] outline-none"
                      style={{
                        background: "var(--alba-surface)",
                        borderColor: "var(--alba-border)",
                        color: "var(--alba-text)",
                      }}
                    />
                    <div className="flex flex-wrap items-center gap-2">
                      <select
                        data-testid="studio-codex-model"
                        aria-label="选择生图模型"
                        value={resolvedCodexImageModel ?? ""}
                        disabled={codexCatalogPending || noCodexImageModelAvailable}
                        onChange={(e) => {
                          const next = e.target.value;
                          setCodexModel(next);
                          onCodexImageModelChange?.(next);
                        }}
                        className="min-w-[160px] rounded border px-2 py-1 font-mono text-[10px] outline-none disabled:opacity-60"
                        style={{
                          background: "var(--alba-surface)",
                          borderColor: "var(--alba-border)",
                          color: "var(--alba-text)",
                        }}
                      >
                        {codexCatalogPending ? (
                          <option value="">正在检测可用生图模型…</option>
                        ) : noCodexImageModelAvailable ? (
                          <option value="">无可用生图模型</option>
                        ) : (
                          codexImageModels.map((m) => (
                            <option key={m.id} value={m.id}>
                              {m.display_name}
                            </option>
                          ))
                        )}
                      </select>
                      <GlassButton
                        type="button"
                        size="sm"
                        material="tinted"
                        data-testid="studio-codex-run-btn"
                        disabled={
                          codexBusy ||
                          busy ||
                          codexCatalogPending ||
                          noCodexImageModelAvailable ||
                          !resolvedCodexImageModel
                        }
                        onClick={() => void handleRunCodexSuperFusion()}
                        icon={<Wand2 />}
                        iconPosition="start"
                        className="flex-1 bg-[#c98434] px-3 text-[11px] text-white dark:bg-[#e2b478] dark:text-[#18181a]"
                      >
                        {codexBusy ? "正在生成并融合…" : "用 Codex GPT 生图并融合原片超清细节"}
                      </GlassButton>
                    </div>
                    {noCodexImageModelAvailable && (
                      <div
                        data-testid="studio-codex-no-model-notice"
                        className="rounded border px-2 py-1 text-[10px]"
                        style={{
                          background: "rgba(226,180,120,0.12)",
                          borderColor: "var(--alba-accent)",
                          color: "var(--alba-accent)",
                        }}
                      >
                        当前目录中未找到支持生图的 GPT 模型
                      </div>
                    )}
                  </div>
                </div>
              )}

              {/* retarget */}
              {selectedOp === "retarget" && (
                <div className="grid grid-cols-2 gap-2.5 text-[10px]">
                  <label className="flex flex-col gap-1">
                    <span style={{ color: "var(--alba-muted)" }}>目标宽度 (px)</span>
                    <input type="number" value={targetW} onChange={(e) => setTargetW(Number(e.target.value) || 1600)} className="rounded border px-2 py-1 font-mono" style={{ background: "var(--alba-panel)", borderColor: "var(--alba-border)" }} />
                  </label>
                  <label className="flex flex-col gap-1">
                    <span style={{ color: "var(--alba-muted)" }}>目标高度 (px)</span>
                    <input type="number" value={targetH} onChange={(e) => setTargetH(Number(e.target.value) || 900)} className="rounded border px-2 py-1 font-mono" style={{ background: "var(--alba-panel)", borderColor: "var(--alba-border)" }} />
                  </label>
                </div>
              )}

              {/* material_transfer */}
              {selectedOp === "material_transfer" && (
                <div className="grid grid-cols-2 gap-2.5 text-[10px]">
                  <div className="col-span-2 flex items-center gap-1.5">
                    <span style={{ color: "var(--alba-muted)" }}>迁移模式：</span>
                    {(
                      [
                        { id: "texture", label: "纸纹与肌理" },
                        { id: "flare", label: "光斑与眩光" },
                        { id: "combined", label: "肌理 + 光斑" },
                      ] as const
                    ).map((m) => (
                      <button
                        key={m.id}
                        type="button"
                        onClick={() => setMaterialMode(m.id)}
                        className="rounded border px-2.5 py-1"
                        style={{
                          background: materialMode === m.id ? "var(--alba-accent-soft)" : "var(--alba-panel)",
                          borderColor: materialMode === m.id ? "var(--alba-accent)" : "var(--alba-border)",
                          color: materialMode === m.id ? "var(--alba-accent)" : "var(--alba-muted)",
                        }}
                      >
                        {m.label}
                      </button>
                    ))}
                  </div>
                  <label className="flex flex-col gap-0.5">
                    <span>肌理移植强度 ({Math.round(strength * 100)}%)</span>
                    <input type="range" min={0.1} max={1} step={0.05} value={strength} onChange={(e) => setStrength(Number(e.target.value))} />
                  </label>
                  <label className="flex flex-col gap-0.5">
                    <span>纹理颗粒大小 ({textureScaleSigma.toFixed(1)} px)</span>
                    <input type="range" min={1} max={12} step={0.5} value={textureScaleSigma} onChange={(e) => setTextureScaleSigma(Number(e.target.value))} />
                  </label>
                  <label className="flex flex-col gap-0.5">
                    <span>光学眩光强度 ({Math.round(flareStrength * 100)}%)</span>
                    <input type="range" min={0} max={1.5} step={0.05} value={flareStrength} onChange={(e) => setFlareStrength(Number(e.target.value))} />
                  </label>
                  <label className="flex flex-col gap-0.5">
                    <span>眩光高光阈值 ({flareThreshold.toFixed(2)})</span>
                    <input type="range" min={0.2} max={0.95} step={0.03} value={flareThreshold} onChange={(e) => setFlareThreshold(Number(e.target.value))} />
                  </label>
                  <label className="col-span-2 flex items-center justify-between rounded border px-2.5 py-1" style={{ background: "var(--alba-panel)", borderColor: "var(--alba-border)" }}>
                    <span>单色纯亮度肌理（仅移植质感不染偏色）</span>
                    <input type="checkbox" checked={monochromeTexture} onChange={(e) => setMonochromeTexture(e.target.checked)} />
                  </label>
                </div>
              )}

              {/* multi_style */}
              {selectedOp === "multi_style" && (
                <div className="space-y-2 text-[10px]">
                  <label className="flex flex-col gap-0.5">
                    <span>多图氛围融合强度 ({Math.round(strength * 100)}%)</span>
                    <input type="range" min={0.1} max={1} step={0.05} value={strength} onChange={(e) => setStrength(Number(e.target.value))} />
                  </label>
                  {overlayPaths.length > 0 && (
                    <div className="space-y-1">
                      <div style={{ color: "var(--alba-muted)" }}>各参考图融合权重：</div>
                      {overlayPaths.map((p, idx) => {
                        const w = styleWeights[p] ?? 1.0;
                        return (
                          <label key={p} className="flex items-center justify-between gap-2">
                            <span className="truncate font-mono">参考 #{idx + 1} · {p.split(/[\\/]/).pop()}</span>
                            <div className="flex items-center gap-1.5">
                              <input
                                type="range"
                                min={0.1}
                                max={2.0}
                                step={0.1}
                                value={w}
                                onChange={(e) => setStyleWeights((prev) => ({ ...prev, [p]: Number(e.target.value) }))}
                                className="w-28"
                              />
                              <span className="w-8 text-right font-mono">{w.toFixed(1)}×</span>
                            </div>
                          </label>
                        );
                      })}
                    </div>
                  )}
                </div>
              )}

              {/* best_moment */}
              {selectedOp === "best_moment" && (
                <div className="grid grid-cols-2 gap-2.5 text-[10px]">
                  <label className="flex items-center justify-between rounded border px-2.5 py-1.5" style={{ background: "var(--alba-panel)", borderColor: "var(--alba-border)" }}>
                    <span>连拍手持自动对齐</span>
                    <input type="checkbox" checked={alignFrames} onChange={(e) => setAlignFrames(e.target.checked)} />
                  </label>
                  <div className="flex items-center gap-1">
                    <span style={{ color: "var(--alba-muted)" }}>择优网格：</span>
                    {(
                      [
                        { label: "2×2", g: [2, 2] as [number, number] },
                        { label: "3×3", g: [3, 3] as [number, number] },
                        { label: "4×4", g: [4, 4] as [number, number] },
                      ]
                    ).map((item) => {
                      const active = autoGrid[0] === item.g[0] && autoGrid[1] === item.g[1];
                      return (
                        <button
                          key={item.label}
                          type="button"
                          onClick={() => setAutoGrid(item.g)}
                          className="rounded border px-2 py-1"
                          style={{
                            background: active ? "var(--alba-accent-soft)" : "var(--alba-panel)",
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
              )}

              {/* parallax */}
              {selectedOp === "parallax" && (
                <div className="grid grid-cols-2 gap-2.5 text-[10px]">
                  <label className="flex flex-col gap-0.5">
                    <span>输出视差帧数 ({numFrames} 帧)</span>
                    <input type="range" min={4} max={16} step={1} value={numFrames} onChange={(e) => setNumFrames(Number(e.target.value))} />
                  </label>
                  <div className="flex flex-col gap-1">
                    <span style={{ color: "var(--alba-muted)" }}>微轨运镜路径</span>
                    <div className="grid grid-cols-3 gap-1">
                      {(
                        [
                          { id: "sway", label: "左右摇摆" },
                          { id: "orbit", label: "环形绕拍" },
                          { id: "dolly", label: "希区柯克推进" },
                        ] as const
                      ).map((pp) => (
                        <button
                          key={pp.id}
                          type="button"
                          onClick={() => setParallaxPath(pp.id)}
                          className="rounded border py-1"
                          style={{
                            background: parallaxPath === pp.id ? "var(--alba-accent-soft)" : "var(--alba-panel)",
                            borderColor: parallaxPath === pp.id ? "var(--alba-accent)" : "var(--alba-border)",
                            color: parallaxPath === pp.id ? "var(--alba-accent)" : "var(--alba-muted)",
                          }}
                        >
                          {pp.label}
                        </button>
                      ))}
                    </div>
                  </div>
                  <label className="flex flex-col gap-0.5">
                    <span>最大立体视差 ({maxDisparityPx} px)</span>
                    <input type="range" min={4} max={36} value={maxDisparityPx} onChange={(e) => setMaxDisparityPx(Number(e.target.value))} />
                  </label>
                  <label className="flex flex-col gap-0.5">
                    <span>焦平面位置 ({focusPlaneDepth.toFixed(2)})</span>
                    <input type="range" min={0.1} max={0.9} step={0.05} value={focusPlaneDepth} onChange={(e) => setFocusPlaneDepth(Number(e.target.value))} />
                  </label>
                </div>
              )}

              {/* 输出目录 */}
              <div className="flex items-center gap-1.5 border-t pt-2.5" style={{ borderColor: "var(--alba-border)" }}>
                <input
                  type="text"
                  value={outputDir}
                  onChange={(e) => setOutputDir(e.target.value)}
                  placeholder="留空默认保存到首张照片所在文件夹（原片只读，绝不覆盖）"
                  className="min-w-0 flex-1 rounded border px-2 py-1 font-mono text-[10px]"
                  style={{ background: "var(--alba-panel)", borderColor: "var(--alba-border)" }}
                />
                {albaBridge.isDesktop() && (
                  <button
                    type="button"
                    onClick={handlePickOutputDir}
                    className="flex shrink-0 items-center gap-1 rounded border px-2 py-1 text-[10px]"
                    style={{ borderColor: "var(--alba-border-strong)" }}
                  >
                    <FolderOpen size={11} />
                    选目录
                  </button>
                )}
              </div>
            </div>

            {errorMsg && (
              <div
                className="rounded-lg border px-3 py-2 text-[11px]"
                style={{
                  background: "rgba(224,90,79,0.12)",
                  borderColor: "var(--alba-danger)",
                }}
              >
                {errorMsg}
              </div>
            )}

            {/* 3. 成片预览 + 交互式 3D 视差动态循环/鼠标倾斜播放器 */}
            {result && (
              <div
                className="space-y-2 rounded-xl border p-3"
                style={{
                  background: "rgba(88,184,122,0.10)",
                  borderColor: "var(--alba-ok)",
                }}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="flex items-center gap-1.5 font-medium">
                    <CheckCircle2 size={14} style={{ color: "var(--alba-ok)" }} />
                    {result.summary}（{result.elapsed_ms.toFixed(0)} ms）
                  </span>
                  {albaBridge.isDesktop() && (
                    <button
                      type="button"
                      onClick={() => void albaBridge.revealInExplorer(result.output_path)}
                      className="rounded border px-2 py-0.5 text-[10px] font-medium"
                      style={{ borderColor: "var(--alba-ok)" }}
                    >
                      在资源管理器中显示
                    </button>
                  )}
                </div>

                {parallaxFrames.length > 1 ? (
                  <div className="space-y-1.5" data-testid="parallax-3d-player">
                    <div
                      onMouseEnter={() => setParallaxHovering(true)}
                      onMouseLeave={() => setParallaxHovering(false)}
                      onMouseMove={(e) => {
                        const rect = e.currentTarget.getBoundingClientRect();
                        const ratio = Math.max(0, Math.min(0.999, (e.clientX - rect.left) / Math.max(1, rect.width)));
                        setParallaxFrameIdx(Math.floor(ratio * parallaxFrames.length));
                      }}
                      className="relative cursor-ew-resize overflow-hidden rounded-lg border"
                      style={{ background: "#111", borderColor: "var(--alba-accent)" }}
                    >
                      <img
                        src={parallaxFrames[parallaxFrameIdx % parallaxFrames.length]}
                        alt={`3D 视差第 ${parallaxFrameIdx + 1} 帧`}
                        className="max-h-60 w-full object-contain"
                      />
                      <div className="pointer-events-none absolute right-2 bottom-2 rounded-full bg-black/75 px-2.5 py-0.5 font-mono text-[10px] text-[#f5c47c]">
                        帧 {(parallaxFrameIdx % parallaxFrames.length) + 1}/{parallaxFrames.length} · 鼠标左右划动即时立体倾斜
                      </div>
                    </div>
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={() => setParallaxPlaying((p) => !p)}
                        className="flex items-center gap-1 rounded px-2 py-0.5 text-[10px] font-semibold"
                        style={{ background: "var(--alba-accent)", color: "var(--alba-accent-fg)" }}
                      >
                        {parallaxPlaying ? <Pause size={10} /> : <Play size={10} />}
                        {parallaxPlaying ? "暂停循环" : "循环播放"}
                      </button>
                      <input
                        type="range"
                        min={0}
                        max={parallaxFrames.length - 1}
                        value={parallaxFrameIdx % parallaxFrames.length}
                        onChange={(e) => {
                          setParallaxPlaying(false);
                          setParallaxFrameIdx(Number(e.target.value));
                        }}
                        className="flex-1 accent-[#e2b478]"
                      />
                    </div>
                  </div>
                ) : (
                  result.preview_data_url && (
                    <img
                      src={result.preview_data_url}
                      alt="合成成片预览"
                      className="max-h-56 w-full rounded-lg border object-contain"
                      style={{ background: "#111", borderColor: "var(--alba-border)" }}
                    />
                  )
                )}

                <div className="truncate font-mono text-[10px]" style={{ color: "var(--alba-muted)" }}>
                  {result.output_path}
                </div>
              </div>
            )}
          </div>
        </div>

        {/* 底栏 */}
        <div
          className="flex items-center justify-between gap-3 border-t px-5 py-3"
          style={{ borderColor: "var(--alba-border)" }}
        >
          <span
            data-testid="studio-footer-notice"
            className="min-w-0 flex-1 text-[10px] leading-snug"
            style={{ color: "var(--alba-subtle)" }}
          >
            拼图、多图合成与超清融合均在本机高速完成；使用 Codex GPT 生图时会将当前照片预览交给本机已配置的 Codex 工具处理
          </span>
          <div className="flex items-center gap-2">
            <GlassButton
              size="sm"
              material="tinted"
              onClick={onClose}
              className="bg-white/85 px-3.5 text-[11px] text-[#57575e] dark:bg-[#32323a] dark:text-[#b4b4bc]"
            >
              关闭
            </GlassButton>
            <GlassButton
              size="sm"
              material="tinted"
              disabled={busy}
              onClick={handleRun}
              icon={<Sparkles />}
              iconPosition="start"
              className="bg-[#c98434] px-4 text-[11px] text-white dark:bg-[#e2b478] dark:text-[#18181a]"
            >
              {busy ? "正在合成…" : `开始合成 · ${activeCard.label}`}
            </GlassButton>
          </div>
        </div>
      </div>
    </div>
  );
};
