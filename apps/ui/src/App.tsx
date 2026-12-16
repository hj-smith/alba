import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  Bot,
  Columns2,
  Command,
  Grid2x2,
  LayoutGrid,
  MessageSquarePlus,
  Moon,
  PanelLeft,
  RotateCcw,
  SlidersHorizontal,
  Sparkles,
  Sun,
  Undo2,
  Redo2,
  ZoomIn,
} from "lucide-react";
import {
  computeHistogramFromScene,
  UNIFORM_BYTE_SIZE,
} from "./canvas/WebGpuCanvas";
import {
  getOrCreateScene,
  loadImageUrlAsScene,
  type GeneratedScene,
} from "./canvas/syntheticAssets";
import { AiCollaboratorDrawer } from "./components/AiCollaboratorDrawer";
import { CommandPalette, type PaletteCommand } from "./components/CommandPalette";
import { DevelopSlider } from "./components/DevelopSlider";
import { FeedbackUpdaterModal } from "./components/FeedbackUpdaterModal";
import { GpuViewport } from "./components/GpuViewport";
import { HistogramPanel } from "./components/HistogramPanel";
import { LeftGallerySidebar } from "./components/LeftGallerySidebar";
import { OpticalGeneMap } from "./components/OpticalGeneMap";
import {
  INITIAL_AI_CHAT,
  INITIAL_AI_STEPS,
  INITIAL_ALBUMS,
  INITIAL_BATCH_JOBS,
  INITIAL_LLM_CONFIG,
  INITIAL_PHOTOS,
  INITIAL_PRESET_GENES,
  INITIAL_TASTE_SANDBOX,
} from "./data/initialData";
import {
  DEFAULT_RECIPE,
  type AiChatEntry,
  type AiWhiteboxStep,
  type AlbumItem,
  type BatchQueueJob,
  type CanvasTelemetry,
  type DevelopRecipe,
  type LlmCollaboratorConfig,
  type LoupeState,
  type LutPresetId,
  type PhotoAsset,
  type PhotoFlag,
  type PresetGene,
  type RecipeBranch,
  type TasteSandboxConfig,
  type ThemeMode,
  type ToneMapperMode,
  type ViewMode,
  type ViewportTransform,
} from "./types/alba";

const INITIAL_TELEMETRY: CanvasTelemetry = {
  backend: "initializing",
  fallbackReason: null,
  adapterName: "探测中…",
  shaderF16: false,
  maxBufferSizeMB: 0,
  uniformBytes: UNIFORM_BYTE_SIZE,
  fps: 60,
  frameP50Ms: 0,
  frameP95Ms: 0,
  frameCount: 0,
  imageWidth: 1600,
  imageHeight: 1066,
};

function nowClock(): string {
  const d = new Date();
  return `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`;
}

function mergeDelta(base: DevelopRecipe, delta: Partial<DevelopRecipe> | null): DevelopRecipe {
  if (!delta) return base;
  return { ...base, ...delta };
}

function synthesizeRecipeFromSteps(steps: AiWhiteboxStep[]): DevelopRecipe {
  const out: DevelopRecipe = { ...DEFAULT_RECIPE };
  for (const s of steps) {
    if (!s.enabled || s.strength <= 0) continue;
    const k = s.strength / 100;
    const d = s.delta;
    if (d.exposureEv !== undefined) out.exposureEv += d.exposureEv * k;
    if (d.contrast !== undefined) out.contrast += d.contrast * k;
    if (d.highlights !== undefined) out.highlights += d.highlights * k;
    if (d.shadows !== undefined) out.shadows += d.shadows * k;
    if (d.whites !== undefined) out.whites += d.whites * k;
    if (d.blacks !== undefined) out.blacks += d.blacks * k;
    if (d.tempOffset !== undefined) out.tempOffset += d.tempOffset * k;
    if (d.tintOffset !== undefined) out.tintOffset += d.tintOffset * k;
    if (d.vibrance !== undefined) out.vibrance += d.vibrance * k;
    if (d.saturation !== undefined) out.saturation += d.saturation * k;
    if (d.toneMapper !== undefined) out.toneMapper = d.toneMapper;
    if (d.lutId !== undefined) out.lutId = d.lutId;
    if (d.lutStrength !== undefined) out.lutStrength = Math.round(d.lutStrength * k);
  }
  out.exposureEv = Number(Math.max(-4, Math.min(4, out.exposureEv)).toFixed(2));
  out.contrast = Math.round(Math.max(-100, Math.min(100, out.contrast)));
  out.highlights = Math.round(Math.max(-100, Math.min(100, out.highlights)));
  out.shadows = Math.round(Math.max(-100, Math.min(100, out.shadows)));
  out.whites = Math.round(Math.max(-100, Math.min(100, out.whites)));
  out.blacks = Math.round(Math.max(-100, Math.min(100, out.blacks)));
  out.tempOffset = Math.round(Math.max(-100, Math.min(100, out.tempOffset)));
  out.tintOffset = Math.round(Math.max(-100, Math.min(100, out.tintOffset)));
  out.vibrance = Math.round(Math.max(-100, Math.min(100, out.vibrance)));
  out.saturation = Math.round(Math.max(-100, Math.min(100, out.saturation)));
  return out;
}

export const App: React.FC = () => {
  // ── 视觉主题（ISO 3664 昼夜双中性灰，B 键一键切换）──
  const [theme, setTheme] = useState<ThemeMode>("night");
  const [viewMode, setViewMode] = useState<ViewMode>("darkroom");

  // ── 面板显隐 ──
  const [leftOpen, setLeftOpen] = useState(true);
  const [rightDevelopOpen, setRightDevelopOpen] = useState(true);
  const [rightTab, setRightTab] = useState<"develop" | "presets">("develop");
  const [aiDrawerOpen, setAiDrawerOpen] = useState(true);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [feedbackOpen, setFeedbackOpen] = useState(false);

  // ── 图库 / 相册 / 预设资产（全支持重名与软删除回收站） ──
  const [albums, setAlbums] = useState<AlbumItem[]>(INITIAL_ALBUMS);
  const [photos, setPhotos] = useState<PhotoAsset[]>(INITIAL_PHOTOS);
  const [presets, setPresets] = useState<PresetGene[]>(INITIAL_PRESET_GENES);
  const [activeAlbumId, setActiveAlbumId] = useState<string | "all" | "trash">("all");
  const [activePhotoId, setActivePhotoId] = useState<string>(INITIAL_PHOTOS[0].id);
  const [minRatingFilter, setMinRatingFilter] = useState<number>(0);
  const [flagFilter, setFlagFilter] = useState<"all" | "pick" | "reject">("all");

  // ── 合成/本机纹理缓存 ──
  const [customScenes, setCustomScenes] = useState<Record<string, GeneratedScene>>({});
  const thumbs = useMemo(() => {
    const map: Record<string, string> = {};
    for (const p of photos) {
      if (p.customImageUrl && customScenes[p.id]) {
        map[p.id] = customScenes[p.id].dataUrl;
      } else {
        map[p.id] = getOrCreateScene(p.sceneKind).dataUrl;
      }
    }
    return map;
  }, [photos, customScenes]);

  const activePhoto = useMemo(
    () => photos.find((p) => p.id === activePhotoId) ?? photos[0],
    [photos, activePhotoId],
  );

  const activeScene = useMemo(() => {
    if (activePhoto.customImageUrl && customScenes[activePhoto.id]) {
      return customScenes[activePhoto.id];
    }
    return getOrCreateScene(activePhoto.sceneKind);
  }, [activePhoto, customScenes]);

  const activeBranch = useMemo(
    () =>
      activePhoto.branches.find((b) => b.id === activePhoto.activeBranchId) ??
      activePhoto.branches[0],
    [activePhoto],
  );

  // ── Undo / Redo 历史 ──
  const [undoStack, setUndoStack] = useState<DevelopRecipe[]>([]);
  const [redoStack, setRedoStack] = useState<DevelopRecipe[]>([]);

  // ── 悬停预设预览（不污染真实配方） ──
  const [previewDelta, setPreviewDelta] = useState<Partial<DevelopRecipe> | null>(null);
  const [previewLabel, setPreviewLabel] = useState<string | null>(null);

  const effectiveRecipe = useMemo(
    () => mergeDelta(activeBranch.recipe, previewDelta),
    [activeBranch.recipe, previewDelta],
  );

  // ── 视口、放大镜、原图对比、卷帘与溢出警示 ──
  const [viewport, setViewport] = useState<ViewportTransform>({ zoom: 1, panX: 0, panY: 0 });
  const [loupe, setLoupe] = useState<LoupeState>({
    active: false,
    uvX: 0.5,
    uvY: 0.5,
    radiusPx: 112,
  });
  const [showOriginal, setShowOriginal] = useState(false);
  const [showClipping, setShowClipping] = useState(false);
  const [splitCurtainX, setSplitCurtainX] = useState(-1); // <0 关闭
  const [telemetry, setTelemetry] = useState<CanvasTelemetry>(INITIAL_TELEMETRY);

  // ── 云端大模型暗房协作者状态 ──
  const [llmConfig, setLlmConfig] = useState<LlmCollaboratorConfig>(INITIAL_LLM_CONFIG);
  const [aiSteps, setAiSteps] = useState<AiWhiteboxStep[]>(INITIAL_AI_STEPS);
  const [aiChat, setAiChat] = useState<AiChatEntry[]>(INITIAL_AI_CHAT);
  const [batchJobs, setBatchJobs] = useState<BatchQueueJob[]>(INITIAL_BATCH_JOBS);
  const [sandbox, setSandbox] = useState<TasteSandboxConfig>(INITIAL_TASTE_SANDBOX);
  const [toastMsg, setToastMsg] = useState<string | null>(null);

  const flashToast = useCallback((msg: string) => {
    setToastMsg(msg);
  }, []);

  useEffect(() => {
    if (!toastMsg) return;
    const t = setTimeout(() => setToastMsg(null), 2200);
    return () => clearTimeout(t);
  }, [toastMsg]);

  // 同步 CSS 主题属性
  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  // 实时计算直方图（160×106 轻量缓冲 < 0.8ms，不碰 GPU 像素回读）
  const histogramStats = useMemo(
    () => computeHistogramFromScene(activeScene, effectiveRecipe, showOriginal),
    [activeScene, effectiveRecipe, showOriginal],
  );

  // 修改当前照片激活分支的配方
  const commitRecipe = useCallback(
    (updater: (prev: DevelopRecipe) => DevelopRecipe, pushUndo = true) => {
      setPhotos((prevPhotos) =>
        prevPhotos.map((p) => {
          if (p.id !== activePhoto.id) return p;
          return {
            ...p,
            branches: p.branches.map((b) => {
              if (b.id !== p.activeBranchId) return b;
              if (pushUndo) {
                setUndoStack((st) => [...st.slice(-49), b.recipe]);
                setRedoStack([]);
              }
              return { ...b, recipe: updater(b.recipe) };
            }),
          };
        }),
      );
    },
    [activePhoto.id],
  );

  const handlePatchRecipe = useCallback(
    (patch: Partial<DevelopRecipe>) => {
      commitRecipe((prev) => ({ ...prev, ...patch }), false);
    },
    [commitRecipe],
  );

  const handleUndo = useCallback(() => {
    setUndoStack((st) => {
      if (st.length === 0) return st;
      const previous = st[st.length - 1];
      setRedoStack((r) => [...r, activeBranch.recipe]);
      commitRecipe(() => previous, false);
      return st.slice(0, -1);
    });
  }, [activeBranch.recipe, commitRecipe]);

  const handleRedo = useCallback(() => {
    setRedoStack((st) => {
      if (st.length === 0) return st;
      const next = st[st.length - 1];
      setUndoStack((u) => [...u, activeBranch.recipe]);
      commitRecipe(() => next, false);
      return st.slice(0, -1);
    });
  }, [activeBranch.recipe, commitRecipe]);

  // ── 全局暗房快捷键（B / Z / \ / 1 / 2 / 4 / G / M / A / J / Tab / Ctrl+K / Ctrl+Z）──
  useEffect(() => {
    const isTyping = (target: EventTarget | null) => {
      if (!(target instanceof HTMLElement)) return false;
      const tag = target.tagName;
      return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || target.isContentEditable;
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((v) => !v);
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        if (isTyping(e.target)) return;
        e.preventDefault();
        if (e.shiftKey) handleRedo();
        else handleUndo();
        return;
      }
      if (e.key === "Escape") {
        setPaletteOpen(false);
        setFeedbackOpen(false);
        return;
      }
      if (isTyping(e.target) || e.ctrlKey || e.metaKey || e.altKey) return;

      const k = e.key.toLowerCase();
      if (k === "z" && !e.repeat) {
        setLoupe((prev) => ({ ...prev, active: true }));
      } else if (e.key === "\\" && !e.repeat) {
        setShowOriginal(true);
      } else if (k === "b") {
        setTheme((t) => {
          const next = t === "night" ? "day" : "night";
          flashToast(
            next === "day"
              ? "已切换：日间 50% 中性灯箱灰 (#C8C8CC)"
              : "已切换：夜间暗房中性灰 (#18181A)",
          );
          return next;
        });
      } else if (k === "1") {
        setViewMode("darkroom");
      } else if (k === "2") {
        setViewMode("split2");
      } else if (k === "4") {
        setViewMode("split4");
      } else if (k === "g") {
        setViewMode("gallery");
      } else if (k === "m") {
        setViewMode("genemap");
      } else if (k === "a") {
        setAiDrawerOpen((v) => !v);
      } else if (k === "j") {
        setShowClipping((v) => !v);
      } else if (e.key === "Tab") {
        e.preventDefault();
        setLeftOpen((prev) => {
          const next = !prev;
          setRightDevelopOpen(next);
          return next;
        });
      } else if (k === "p") {
        setPhotos((ps) =>
          ps.map((p) => (p.id === activePhoto.id ? { ...p, flag: "pick" } : p)),
        );
        flashToast(`已标旗留用：${activePhoto.filename}`);
      } else if (k === "x") {
        setPhotos((ps) =>
          ps.map((p) => (p.id === activePhoto.id ? { ...p, flag: "reject" } : p)),
        );
        flashToast(`已标记淘汰：${activePhoto.filename}`);
      }
    };

    const onKeyUp = (e: KeyboardEvent) => {
      if (e.key.toLowerCase() === "z") {
        setLoupe((prev) => ({ ...prev, active: false }));
      } else if (e.key === "\\") {
        setShowOriginal(false);
      }
    };

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
    };
  }, [activePhoto.filename, activePhoto.id, flashToast, handleRedo, handleUndo]);

  // ── 导入本机真实照片 ──
  const handleImportLocalImage = async (file: File) => {
    const url = URL.createObjectURL(file);
    try {
      const loaded = await loadImageUrlAsScene(url);
      const id = `photo-local-${Date.now()}`;
      const branchId = `br-local-${Date.now()}`;
      const newAsset: PhotoAsset = {
        id,
        filename: file.name,
        format: file.name.toLowerCase().endsWith(".dng")
          ? "DNG"
          : file.name.toLowerCase().endsWith(".nef")
            ? "NEF"
            : "JPG",
        camera: "本机导入",
        lens: "GPU 零拷贝纹理",
        megapixels: `${((loaded.width * loaded.height) / 1e6).toFixed(1)} MP`,
        exifSummary: `${loaded.width}×${loaded.height}px · 本机直读`,
        sceneKind: "alpine-sunrise",
        customImageUrl: url,
        rating: 0,
        flag: "none",
        albumId: activeAlbumId === "all" || activeAlbumId === "trash" ? albums[0].id : activeAlbumId,
        trashedAt: null,
        activeBranchId: branchId,
        branches: [
          {
            id: branchId,
            parentId: null,
            label: "原片中性显影",
            author: "human",
            createdAt: nowClock(),
            recipe: { ...DEFAULT_RECIPE },
          },
        ],
      };
      setCustomScenes((prev) => ({ ...prev, [id]: loaded }));
      setPhotos((prev) => [newAsset, ...prev]);
      setActivePhotoId(id);
      setViewMode("darkroom");
      flashToast(`已载入 GPU 纹理：${file.name}`);
    } catch {
      flashToast("无法解析该文件为浏览器图像格式，请使用 JPEG/PNG/WebP 测试");
    }
  };

  // ── AI 协作者白盒步骤联动 ──
  const applyStepsToActiveRecipe = useCallback(
    (nextSteps: AiWhiteboxStep[]) => {
      setAiSteps(nextSteps);
      const nextRecipe = synthesizeRecipeFromSteps(nextSteps);
      commitRecipe(() => nextRecipe, true);
    },
    [commitRecipe],
  );

  const handleForkBranch = useCallback(
    (label: string, customRecipe?: DevelopRecipe, author: RecipeBranch["author"] = "human") => {
      const branchId = `br-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
      const newBranch: RecipeBranch = {
        id: branchId,
        parentId: activeBranch.id,
        label,
        author,
        modelName:
          author === "ai_system2"
            ? llmConfig.roleSlots.find((s) => s.slotId === llmConfig.activeSlotId)?.model
            : undefined,
        createdAt: nowClock(),
        recipe: customRecipe ?? { ...activeBranch.recipe },
      };
      setPhotos((ps) =>
        ps.map((p) =>
          p.id === activePhoto.id
            ? { ...p, activeBranchId: branchId, branches: [...p.branches, newBranch] }
            : p,
        ),
      );
      flashToast(`已创建配方分支：${label}`);
    },
    [activeBranch, activePhoto.id, flashToast, llmConfig],
  );

  const handleSendAiPrompt = useCallback(
    (prompt: string) => {
      const slot =
        llmConfig.roleSlots.find((s) => s.slotId === llmConfig.activeSlotId) ??
        llmConfig.roleSlots[0];
      const userMsg: AiChatEntry = {
        id: `u-${Date.now()}`,
        role: "user",
        timestamp: nowClock(),
        content: prompt,
      };

      const lower = prompt.toLowerCase();
      let newSteps: AiWhiteboxStep[];
      let replyText: string;

      if (lower.includes("黑白") || lower.includes("银盐") || lower.includes("mono")) {
        newSteps = [
          {
            id: `s-${Date.now()}-1`,
            label: "高反差明暗骨架",
            reason: "对比度 +40、黑色 -18、高光 -24，塑造银盐立体感",
            enabled: true,
            strength: 100,
            delta: { contrast: 40, blacks: -18, highlights: -24, toneMapper: "agx" },
          },
          {
            id: `s-${Date.now()}-2`,
            label: "Leica Monochrom 外观层",
            reason: "饱和度归零并叠合 85% Leica Mono 3D LUT",
            enabled: true,
            strength: 90,
            delta: { saturation: -100, lutId: "leica-mono", lutStrength: 85 },
          },
        ];
        replyText = "已按银盐黑白思路生成新分支并拆成 2 条白盒步骤，画布已 60fps 实时刷新。";
        handleForkBranch("AI 银盐黑白 PK", synthesizeRecipeFromSteps(newSteps), "ai_system2");
      } else if (lower.includes("胶片") || lower.includes("2383") || lower.includes("电影")) {
        newSteps = [
          {
            id: `s-${Date.now()}-1`,
            label: "电影胶片反差与高光滚降",
            reason: "切换 Filmic 色调映射，高光 -30、阴影 +16、对比 +24",
            enabled: true,
            strength: 100,
            delta: { contrast: 24, highlights: -30, shadows: 16, toneMapper: "filmic" },
          },
          {
            id: `s-${Date.now()}-2`,
            label: "Kodak 2383 青橙印片 LUT",
            reason: "色温 +12 叠加 Kodak 2383 3D LUT 72%，保留自然肤色与天空通透",
            enabled: true,
            strength: 100,
            delta: { tempOffset: 12, vibrance: 14, lutId: "kodak-2383", lutStrength: 72 },
          },
        ];
        replyText = `已按「${prompt}」通过 ${slot.model} 生成 2 条胶片白盒步骤（当前品味沙盒：${sandbox.sandboxEnabled ? "独立探索模式" : `品味权重 ${sandbox.personalTasteWeight}%`}）。`;
      } else if (lower.includes("蓝调") || lower.includes("冷")) {
        newSteps = [
          {
            id: `s-${Date.now()}-1`,
            label: "冷青大气白平衡",
            reason: "相对色温 -30、色调 -6，强化蓝调冷清通透感",
            enabled: true,
            strength: 100,
            delta: { tempOffset: -30, tintOffset: -6, exposureEv: 0.1 },
          },
          {
            id: `s-${Date.now()}-2`,
            label: "防死黑暗部保护 + Sigmoid",
            reason: "阴影 +42、黑色 +8、高光 -28，避免夜景死黑塌陷",
            enabled: true,
            strength: 100,
            delta: { shadows: 42, blacks: 8, highlights: -28, toneMapper: "sigmoid" },
          },
          {
            id: `s-${Date.now()}-3`,
            label: "OkLCh 克制自然饱和",
            reason: "OkLCh 自然饱和度 +18，防止高饱和灯牌偏色",
            enabled: true,
            strength: 85,
            delta: { vibrance: 18, lutId: "classic-chrome", lutStrength: 34 },
          },
        ];
        replyText = "已完成蓝调冷清显影，并严格保护夜景暗部细节不死黑。你可以按住 `\\` 随时瞬切原片对比。";
      } else {
        newSteps = [
          {
            id: `s-${Date.now()}-1`,
            label: "雪峰高光无损压回",
            reason: "解析式 AgX 配合高光 -45、白色 +8，消除高光平灰",
            enabled: true,
            strength: 100,
            delta: { highlights: -45, whites: 8, exposureEv: 0.22, toneMapper: "agx" },
          },
          {
            id: `s-${Date.now()}-2`,
            label: "前景暗部与立体反差",
            reason: "阴影 +36、对比 +16、黑色 -6，拉开远山与松林层次",
            enabled: true,
            strength: 100,
            delta: { shadows: 36, contrast: 16, blacks: -6 },
          },
          {
            id: `s-${Date.now()}-3`,
            label: "晨曦色温与 Alpine Dawn LUT",
            reason: "色温 +16、OkLCh 自然饱和度 +24、Alpine Dawn LUT 44%",
            enabled: true,
            strength: 95,
            delta: { tempOffset: 16, vibrance: 24, lutId: "alpine-dawn", lutStrength: 44 },
          },
        ];
        replyText = `已按「${prompt}」拆解 3 条白盒参数步骤并在画布实时执行（112 字节 Uniform 零拷贝更新）。`;
      }

      applyStepsToActiveRecipe(newSteps);
      const botMsg: AiChatEntry = {
        id: `a-${Date.now() + 1}`,
        role: "assistant",
        modelLabel: `${slot.model} · ${slot.provider}`,
        timestamp: nowClock(),
        content: replyText,
        appliedSteps: newSteps.length,
      };
      setAiChat((prev) => [...prev, userMsg, botMsg]);
    },
    [applyStepsToActiveRecipe, handleForkBranch, llmConfig, sandbox],
  );

  // ── Ctrl+K 全局命令面板条目 ──
  const paletteCommands: PaletteCommand[] = useMemo(
    () => [
      {
        id: "cmd-theme",
        category: "外观",
        label: `切换昼夜中性灰（当前：${theme === "night" ? "夜间暗房" : "日间灯箱"}）`,
        shortcut: "B",
        run: () => setTheme((t) => (t === "night" ? "day" : "night")),
      },
      {
        id: "cmd-darkroom",
        category: "视图",
        label: "进入静室暗房单图精修",
        shortcut: "1",
        run: () => setViewMode("darkroom"),
      },
      {
        id: "cmd-split2",
        category: "视图",
        label: "进入同步双镜对照（2-Up）",
        shortcut: "2",
        run: () => setViewMode("split2"),
      },
      {
        id: "cmd-split4",
        category: "视图",
        label: "进入四方同步对照（4-Up 盲选/PK）",
        shortcut: "4",
        run: () => setViewMode("split4"),
      },
      {
        id: "cmd-gallery",
        category: "视图",
        label: "进入图库选片光桌",
        shortcut: "G",
        run: () => setViewMode("gallery"),
      },
      {
        id: "cmd-genemap",
        category: "预设",
        label: "打开二维光学基因星图工作台",
        shortcut: "M",
        run: () => setViewMode("genemap"),
      },
      {
        id: "cmd-ai",
        category: "AI 协作者",
        label: `${aiDrawerOpen ? "收起" : "展开"}云端大模型暗房协作者抽屉`,
        shortcut: "A",
        run: () => setAiDrawerOpen((v) => !v),
      },
      {
        id: "cmd-ai-batch",
        category: "AI 协作者",
        label: "切至后台静默批量托管队列",
        run: () => {
          setAiDrawerOpen(true);
          setLlmConfig((c) => ({ ...c, workMode: "headless_batch" }));
        },
      },
      {
        id: "cmd-curtain",
        category: "对比",
        label: splitCurtainX >= 0 ? "关闭卷帘对比" : "开启画布卷帘对比 (Before/After)",
        run: () => {
          setViewMode("darkroom");
          setSplitCurtainX((x) => (x >= 0 ? -1 : 0.5));
        },
      },
      {
        id: "cmd-clip",
        category: "校色",
        label: showClipping ? "关闭高光/暗部溢出警示" : "开启高光/暗部溢出警示",
        shortcut: "J",
        run: () => setShowClipping((v) => !v),
      },
      {
        id: "cmd-reset",
        category: "显影",
        label: "重置当前照片所有显影参数",
        run: () => {
          commitRecipe(() => ({ ...DEFAULT_RECIPE }), true);
          flashToast("已重置当前分支参数");
        },
      },
      {
        id: "cmd-feedback",
        category: "系统",
        label: "自动更新状态、DX12 着色器自检与一键反馈",
        run: () => setFeedbackOpen(true),
      },
    ],
    [aiDrawerOpen, commitRecipe, flashToast, showClipping, splitCurtainX, theme],
  );

  // ── 四方对照用的 4 套配方 ──
  const quadConfigs = useMemo(() => {
    const branch2 = activePhoto.branches[1]?.recipe ?? {
      ...DEFAULT_RECIPE,
      contrast: 18,
      highlights: -36,
      shadows: 30,
      tempOffset: 16,
      vibrance: 22,
      lutId: "alpine-dawn" as LutPresetId,
      lutStrength: 45,
    };
    const branch3 = activePhoto.branches[2]?.recipe ?? {
      ...DEFAULT_RECIPE,
      contrast: 26,
      highlights: -26,
      shadows: 14,
      tempOffset: -10,
      toneMapper: "filmic" as ToneMapperMode,
      lutId: "kodak-2383" as LutPresetId,
      lutStrength: 70,
    };
    return [
      { id: "q-orig", label: "① 原片基准", sub: "未显影", recipe: DEFAULT_RECIPE, forceOrig: true },
      {
        id: "q-cur",
        label: `② 当前精修`,
        sub: activeBranch.label,
        recipe: effectiveRecipe,
        forceOrig: false,
      },
      {
        id: "q-a",
        label: "③ 候选 A · 晨曦通透",
        sub: "AgX + Alpine Dawn",
        recipe: branch2,
        forceOrig: false,
      },
      {
        id: "q-b",
        label: "④ 候选 B · 胶片电影",
        sub: "Filmic + Kodak 2383",
        recipe: branch3,
        forceOrig: false,
      },
    ];
  }, [activeBranch.label, activePhoto.branches, effectiveRecipe]);

  const handleLoupeMove = useCallback((uvX: number, uvY: number) => {
    setLoupe((prev) => ({ ...prev, uvX, uvY }));
  }, []);

  const navItems: Array<{ id: ViewMode; label: string; icon: React.ReactNode; keyHint: string }> = [
    { id: "gallery", label: "图库选片", icon: <LayoutGrid size={13} />, keyHint: "G" },
    { id: "darkroom", label: "静室暗房", icon: <SlidersHorizontal size={13} />, keyHint: "1" },
    { id: "split2", label: "双镜对照", icon: <Columns2 size={13} />, keyHint: "2" },
    { id: "split4", label: "四方对照", icon: <Grid2x2 size={13} />, keyHint: "4" },
    { id: "genemap", label: "灵感与基因星图", icon: <Sparkles size={13} />, keyHint: "M" },
  ];

  return (
    <div
      className="flex h-screen w-screen flex-col overflow-hidden"
      style={{ background: "var(--alba-canvas)", color: "var(--alba-text)" }}
    >
      {/* ── 顶部极简光学导航栏（38px） ── */}
      <header
        className="flex h-[40px] shrink-0 items-center justify-between border-b px-3"
        style={{
          background: "var(--alba-panel)",
          borderColor: "var(--alba-border)",
        }}
      >
        {/* 左侧品牌 + 侧栏切换 + 当前照片 EXIF */}
        <div className="flex min-w-0 items-center gap-2.5">
          <button
            type="button"
            onClick={() => setLeftOpen((v) => !v)}
            className="rounded p-1 transition-colors hover:opacity-80"
            style={{ color: leftOpen ? "var(--alba-accent)" : "var(--alba-muted)" }}
            title="折叠左侧图库与胶片带 (Tab)"
          >
            <PanelLeft size={15} />
          </button>

          <div className="flex items-center gap-1.5">
            <span
              className="inline-block h-2.5 w-2.5 rounded-full"
              style={{
                background:
                  "conic-gradient(from 220deg, var(--alba-accent) 0deg 140deg, var(--alba-subtle) 140deg 360deg)",
              }}
            />
            <span className="text-[12px] font-semibold tracking-wide">Alba</span>
            <span className="text-[11px]" style={{ color: "var(--alba-muted)" }}>
              晨曦
            </span>
          </div>

          <span style={{ color: "var(--alba-border-strong)" }}>|</span>

          <div className="hidden min-w-0 items-center gap-1.5 text-[11px] xl:flex">
            <span className="truncate font-mono font-medium">{activePhoto.filename}</span>
            <span className="truncate text-[10px]" style={{ color: "var(--alba-muted)" }}>
              {activePhoto.megapixels} · {activePhoto.exifSummary}
            </span>
          </div>
        </div>

        {/* 中央一体化视图分段导航 */}
        <nav
          className="flex items-center gap-0.5 rounded-lg border p-0.5"
          style={{
            background: "var(--alba-surface)",
            borderColor: "var(--alba-border)",
          }}
        >
          {navItems.map((item) => {
            const active = viewMode === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setViewMode(item.id)}
                title={`${item.label} (${item.keyHint})`}
                className="flex items-center gap-1.5 rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors"
                style={{
                  background: active ? "var(--alba-accent-soft)" : "transparent",
                  color: active ? "var(--alba-accent)" : "var(--alba-muted)",
                }}
              >
                {item.icon}
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        {/* 右侧：昼夜中性灰(B) + Ctrl+K + AI 协作者 + 反馈/更新 */}
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setTheme((t) => (t === "night" ? "day" : "night"))}
            title="一键切换夜间暗房灰 / 日间 50% 中性灯箱灰 (B)"
            className="flex items-center gap-1 rounded-md border px-2 py-1 text-[11px] transition-colors"
            style={{
              background: "var(--alba-surface)",
              borderColor: "var(--alba-border)",
              color: "var(--alba-text)",
            }}
          >
            {theme === "night" ? <Moon size={12} /> : <Sun size={12} />}
            <span className="hidden sm:inline">
              {theme === "night" ? "夜间暗房" : "日间中灰"}
            </span>
            <kbd className="font-mono text-[9px]" style={{ color: "var(--alba-subtle)" }}>
              B
            </kbd>
          </button>

          <button
            type="button"
            onClick={() => setPaletteOpen(true)}
            title="全局命令面板 (Ctrl+K)"
            className="flex items-center gap-1 rounded-md border px-2 py-1 text-[11px]"
            style={{
              background: "var(--alba-surface)",
              borderColor: "var(--alba-border)",
              color: "var(--alba-muted)",
            }}
          >
            <Command size={12} />
            <span className="font-mono text-[10px]">Ctrl+K</span>
          </button>

          <button
            type="button"
            onClick={() => setAiDrawerOpen((v) => !v)}
            title="展开/收起云端大模型暗房协作者 (A)"
            className="flex items-center gap-1 rounded-md border px-2 py-1 text-[11px] font-medium transition-colors"
            style={{
              background: aiDrawerOpen ? "var(--alba-accent-soft)" : "var(--alba-surface)",
              borderColor: aiDrawerOpen ? "var(--alba-accent)" : "var(--alba-border)",
              color: aiDrawerOpen ? "var(--alba-accent)" : "var(--alba-text)",
            }}
          >
            <Bot size={13} />
            <span>AI 协作者</span>
          </button>

          <button
            type="button"
            onClick={() => setFeedbackOpen(true)}
            title="自动更新、DX12 着色器校验与一键反馈"
            className="rounded-md border p-1.5"
            style={{
              background: "var(--alba-surface)",
              borderColor: "var(--alba-border)",
              color: "var(--alba-muted)",
            }}
          >
            <MessageSquarePlus size={13} />
          </button>
        </div>
      </header>

      {/* ── 主工作区 ── */}
      <div className="flex min-h-0 flex-1 overflow-hidden">
        {/* 左侧可折叠图库/胶片带 */}
        <LeftGallerySidebar
          open={leftOpen}
          albums={albums}
          photos={photos}
          thumbs={thumbs}
          activeAlbumId={activeAlbumId}
          activePhotoId={activePhoto.id}
          minRatingFilter={minRatingFilter}
          flagFilter={flagFilter}
          onSelectAlbum={setActiveAlbumId}
          onCreateAlbum={(name) => {
            setAlbums((prev) => [
              ...prev,
              { id: `alb-${Date.now()}-${Math.random().toString(36).slice(2, 5)}`, name, trashedAt: null },
            ]);
            flashToast(`已新建相册（允许重名）：${name}`);
          }}
          onTrashAlbum={(id) => {
            setAlbums((prev) =>
              prev.map((a) => (a.id === id ? { ...a, trashedAt: new Date().toISOString() } : a)),
            );
            flashToast("相册已移入回收站，可随时恢复");
          }}
          onRestoreAlbum={(id) => {
            setAlbums((prev) =>
              prev.map((a) => (a.id === id ? { ...a, trashedAt: null } : a)),
            );
            flashToast("相册已从回收站恢复");
          }}
          onSelectPhoto={(id) => {
            setActivePhotoId(id);
            if (viewMode === "gallery") setViewMode("darkroom");
          }}
          onRatePhoto={(id, rating) =>
            setPhotos((ps) => ps.map((p) => (p.id === id ? { ...p, rating } : p)))
          }
          onFlagPhoto={(id, flag: PhotoFlag) =>
            setPhotos((ps) => ps.map((p) => (p.id === id ? { ...p, flag } : p)))
          }
          onTrashPhoto={(id) => {
            setPhotos((ps) =>
              ps.map((p) => (p.id === id ? { ...p, trashedAt: new Date().toISOString() } : p)),
            );
            flashToast("照片记录已移入回收站（原片永不改动）");
          }}
          onRestorePhoto={(id) => {
            setPhotos((ps) => ps.map((p) => (p.id === id ? { ...p, trashedAt: null } : p)));
            flashToast("照片记录已恢复");
          }}
          onMinRatingChange={setMinRatingFilter}
          onFlagFilterChange={setFlagFilter}
          onImportLocalImage={handleImportLocalImage}
        />

        {/* 中央零拷贝 GPU 主视口区 */}
        <main className="relative flex min-w-0 flex-1 flex-col overflow-hidden">
          <div className="relative min-h-0 flex-1">
            {viewMode === "gallery" && (
              <div className="h-full overflow-y-auto p-6">
                <div className="mb-4 flex items-center justify-between">
                  <div>
                    <h2 className="m-0 text-[15px] font-semibold">光桌选片 · 空间连续画廊</h2>
                    <p className="m-0 text-[11px]" style={{ color: "var(--alba-muted)" }}>
                      双击任意卡片平滑切入静室暗房 · P 留用 / X 淘汰 / 软删进回收站
                    </p>
                  </div>
                </div>
                <div className="grid grid-cols-2 gap-4 lg:grid-cols-3 xl:grid-cols-4">
                  {photos
                    .filter((p) => !p.trashedAt)
                    .map((p) => (
                      <div
                        key={p.id}
                        onClick={() => setActivePhotoId(p.id)}
                        onDoubleClick={() => {
                          setActivePhotoId(p.id);
                          setViewMode("darkroom");
                        }}
                        className="cursor-pointer overflow-hidden rounded-xl border transition-transform hover:-translate-y-0.5"
                        style={{
                          background: "var(--alba-panel)",
                          borderColor:
                            p.id === activePhoto.id ? "var(--alba-accent)" : "var(--alba-border)",
                        }}
                      >
                        <div className="aspect-[3/2] bg-black/30">
                          <img
                            src={thumbs[p.id]}
                            alt={p.filename}
                            className="h-full w-full object-cover"
                          />
                        </div>
                        <div className="p-3">
                          <div className="flex items-center justify-between">
                            <span className="font-mono text-[12px] font-semibold">{p.filename}</span>
                            <span className="text-[10px]" style={{ color: "var(--alba-accent)" }}>
                              {"★".repeat(p.rating)}
                            </span>
                          </div>
                          <div className="mt-1 text-[10px]" style={{ color: "var(--alba-muted)" }}>
                            {p.camera} · {p.megapixels}
                          </div>
                          <div className="text-[10px]" style={{ color: "var(--alba-subtle)" }}>
                            {p.exifSummary} · {p.branches.length} 分支
                          </div>
                        </div>
                      </div>
                    ))}
                </div>
              </div>
            )}

            {viewMode === "darkroom" && (
              <GpuViewport
                scene={activeScene}
                recipe={effectiveRecipe}
                viewport={viewport}
                loupe={loupe}
                showOriginal={showOriginal}
                showClipping={showClipping}
                splitCurtainX={splitCurtainX}
                label={previewLabel ? `预览：${previewLabel}` : activeBranch.label}
                sublabel={`${Math.round(viewport.zoom * 100)}%`}
                active
                onViewportChange={setViewport}
                onLoupeMove={handleLoupeMove}
                onTelemetry={setTelemetry}
                onSplitCurtainChange={setSplitCurtainX}
              />
            )}

            {viewMode === "split2" && (
              <div className="grid h-full w-full grid-cols-2 gap-1 p-1">
                <GpuViewport
                  scene={activeScene}
                  recipe={DEFAULT_RECIPE}
                  viewport={viewport}
                  loupe={loupe}
                  showOriginal
                  showClipping={false}
                  label="左镜 · 原片基准"
                  sublabel="100% 同步缩放平移"
                  onViewportChange={setViewport}
                  onLoupeMove={handleLoupeMove}
                />
                <GpuViewport
                  scene={activeScene}
                  recipe={effectiveRecipe}
                  viewport={viewport}
                  loupe={loupe}
                  showOriginal={showOriginal}
                  showClipping={showClipping}
                  label={`右镜 · ${activeBranch.label}`}
                  sublabel={`${effectiveRecipe.toneMapper.toUpperCase()} · 60fps`}
                  active
                  onViewportChange={setViewport}
                  onLoupeMove={handleLoupeMove}
                  onTelemetry={setTelemetry}
                />
              </div>
            )}

            {viewMode === "split4" && (
              <div className="grid h-full w-full grid-cols-2 grid-rows-2 gap-1 p-1">
                {quadConfigs.map((q, idx) => (
                  <GpuViewport
                    key={q.id}
                    scene={activeScene}
                    recipe={q.recipe}
                    viewport={viewport}
                    loupe={loupe}
                    showOriginal={q.forceOrig || showOriginal}
                    showClipping={!q.forceOrig && showClipping}
                    label={q.label}
                    sublabel={q.sub}
                    active={idx === 1}
                    onViewportChange={setViewport}
                    onLoupeMove={handleLoupeMove}
                    onTelemetry={idx === 1 ? setTelemetry : undefined}
                    onSelect={() => {
                      if (idx >= 2) {
                        commitRecipe(() => ({ ...q.recipe }), true);
                        flashToast(`已采纳 ${q.label} 到当前精修`);
                      }
                    }}
                  />
                ))}
              </div>
            )}

            {viewMode === "genemap" && (
              <div className="grid h-full w-full grid-cols-[1fr_340px] gap-2 p-2">
                <GpuViewport
                  scene={activeScene}
                  recipe={effectiveRecipe}
                  viewport={viewport}
                  loupe={loupe}
                  showOriginal={showOriginal}
                  showClipping={showClipping}
                  label={previewLabel ?? `当前基因 · ${activeBranch.label}`}
                  sublabel="光标在右侧星图滑行 60fps 实时预览"
                  active
                  onViewportChange={setViewport}
                  onLoupeMove={handleLoupeMove}
                  onTelemetry={setTelemetry}
                />
                <div
                  className="overflow-y-auto rounded-xl border p-3"
                  style={{
                    background: "var(--alba-panel)",
                    borderColor: "var(--alba-border)",
                  }}
                >
                  <OpticalGeneMap
                    presets={presets}
                    currentRecipe={activeBranch.recipe}
                    onPreviewDelta={(d, lbl) => {
                      setPreviewDelta(d);
                      setPreviewLabel(lbl ?? null);
                    }}
                    onApplyPreset={(preset) => {
                      commitRecipe((prev) => ({ ...prev, ...preset.delta }), true);
                      setPreviewDelta(null);
                      setPreviewLabel(null);
                      flashToast(`已应用光学基因：${preset.name}`);
                    }}
                    onCreatePreset={(name) => {
                      const newGene: PresetGene = {
                        id: `gene-custom-${Date.now()}`,
                        name,
                        sourceKind: "custom",
                        warmth: Math.max(-1, Math.min(1, activeBranch.recipe.tempOffset / 50)),
                        contrastAxis: Math.max(-1, Math.min(1, activeBranch.recipe.contrast / 50)),
                        category: "自建",
                        delta: { ...activeBranch.recipe },
                        trashedAt: null,
                      };
                      setPresets((prev) => [newGene, ...prev]);
                      flashToast(`已保存预设（允许重名）：${name}`);
                    }}
                    onTrashPreset={(id) =>
                      setPresets((prev) =>
                        prev.map((p) =>
                          p.id === id ? { ...p, trashedAt: new Date().toISOString() } : p,
                        ),
                      )
                    }
                    onRestorePreset={(id) =>
                      setPresets((prev) =>
                        prev.map((p) => (p.id === id ? { ...p, trashedAt: null } : p)),
                      )
                    }
                  />
                </div>
              </div>
            )}

            {/* 轻柔悬浮反馈 Toast */}
            {toastMsg && (
              <div
                className="pointer-events-none absolute top-3 left-1/2 z-30 -translate-x-1/2 rounded-full border px-3.5 py-1 text-[11px] font-medium shadow-lg alba-glass"
                style={{
                  borderColor: "var(--alba-accent)",
                  color: "var(--alba-text)",
                }}
              >
                {toastMsg}
              </div>
            )}
          </div>

          {/* ── 底部暗房毛玻璃控制与零拷贝 GPU 遥测条（34px） ── */}
          <footer
            className="flex h-[34px] shrink-0 items-center justify-between border-t px-3 text-[10px]"
            style={{
              background: "var(--alba-panel)",
              borderColor: "var(--alba-border)",
            }}
          >
            {/* 左侧画布快捷微操 */}
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() =>
                  setViewport((v) =>
                    Math.abs(v.zoom - 1) < 0.08
                      ? { zoom: 2.5, panX: 0, panY: 0 }
                      : { zoom: 1, panX: 0, panY: 0 },
                  )
                }
                className="flex items-center gap-1 rounded border px-2 py-0.5 font-mono tabular-nums"
                style={{
                  borderColor: "var(--alba-border)",
                  color: "var(--alba-text)",
                }}
                title="点击或双击画布切换适应/放大"
              >
                <ZoomIn size={11} />
                {Math.round(viewport.zoom * 100)}%
              </button>

              <button
                type="button"
                onPointerDown={() => setLoupe((l) => ({ ...l, active: true }))}
                onPointerUp={() => setLoupe((l) => ({ ...l, active: false }))}
                onPointerLeave={() => setLoupe((l) => ({ ...l, active: false }))}
                className="rounded border px-2 py-0.5"
                style={{
                  background: loupe.active ? "var(--alba-accent-soft)" : "transparent",
                  borderColor: loupe.active ? "var(--alba-accent)" : "var(--alba-border)",
                  color: loupe.active ? "var(--alba-accent)" : "var(--alba-muted)",
                }}
                title="按住 Z 键在光标处弹出 100% 局部光学放大镜"
              >
                100% 放大镜 (Z)
              </button>

              <button
                type="button"
                onPointerDown={() => setShowOriginal(true)}
                onPointerUp={() => setShowOriginal(false)}
                onPointerLeave={() => setShowOriginal(false)}
                className="rounded border px-2 py-0.5"
                style={{
                  background: showOriginal ? "var(--alba-accent-soft)" : "transparent",
                  borderColor: showOriginal ? "var(--alba-accent)" : "var(--alba-border)",
                  color: showOriginal ? "var(--alba-accent)" : "var(--alba-muted)",
                }}
                title="按住 \ 键瞬切原片对比"
              >
                按住对比原片 (\)
              </button>

              <button
                type="button"
                onClick={() => {
                  if (viewMode !== "darkroom") setViewMode("darkroom");
                  setSplitCurtainX((x) => (x >= 0 ? -1 : 0.5));
                }}
                className="rounded border px-2 py-0.5"
                style={{
                  background: splitCurtainX >= 0 ? "var(--alba-accent-soft)" : "transparent",
                  borderColor: splitCurtainX >= 0 ? "var(--alba-accent)" : "var(--alba-border)",
                  color: splitCurtainX >= 0 ? "var(--alba-accent)" : "var(--alba-muted)",
                }}
              >
                卷帘
              </button>
            </div>

            {/* 右侧实时 GPU 零拷贝遥测（WebGPU / f16 / maxBufferSize / Uniform 字节 / p50 / p95） */}
            <div className="flex items-center gap-2.5 font-mono tabular-nums">
              <span
                className="rounded px-1.5 py-0.5 font-semibold uppercase"
                style={{
                  background:
                    telemetry.backend === "webgpu"
                      ? "rgba(88, 184, 122, 0.16)"
                      : "var(--alba-accent-soft)",
                  color:
                    telemetry.backend === "webgpu" ? "var(--alba-ok)" : "var(--alba-accent)",
                }}
                title={telemetry.fallbackReason ?? telemetry.adapterName}
              >
                {telemetry.backend}
                {telemetry.backend === "webgpu" ? (telemetry.shaderF16 ? " · f16" : " · f32") : ""}
              </span>
              <span className="hidden md:inline" style={{ color: "var(--alba-muted)" }}>
                Uniform {telemetry.uniformBytes}B
              </span>
              {telemetry.maxBufferSizeMB > 0 && (
                <span className="hidden lg:inline" style={{ color: "var(--alba-subtle)" }}>
                  MaxBuf {telemetry.maxBufferSizeMB}MB
                </span>
              )}
              <span style={{ color: "var(--alba-text)" }}>{telemetry.fps} FPS</span>
              <span style={{ color: "var(--alba-muted)" }}>
                p50 {telemetry.frameP50Ms.toFixed(2)}ms · p95 {telemetry.frameP95Ms.toFixed(2)}ms
              </span>
            </div>
          </footer>
        </main>

        {/* ── 右侧精修滑块控台 + 内嵌预设星图抽屉（276px） ── */}
        {rightDevelopOpen && (
          <aside
            className="flex h-full w-[276px] shrink-0 flex-col border-l"
            style={{
              background: "var(--alba-panel)",
              borderColor: "var(--alba-border)",
            }}
          >
            {/* 控台顶部标签 + 撤销/重做/重置 */}
            <div
              className="flex items-center justify-between border-b px-2.5 py-2"
              style={{ borderColor: "var(--alba-border)" }}
            >
              <div
                className="flex items-center gap-1 rounded-md p-0.5 text-[11px]"
                style={{ background: "var(--alba-surface)" }}
              >
                <button
                  type="button"
                  onClick={() => setRightTab("develop")}
                  className="rounded px-2 py-0.5 font-medium"
                  style={{
                    background: rightTab === "develop" ? "var(--alba-accent-soft)" : "transparent",
                    color: rightTab === "develop" ? "var(--alba-accent)" : "var(--alba-muted)",
                  }}
                >
                  光学精修
                </button>
                <button
                  type="button"
                  onClick={() => setRightTab("presets")}
                  className="rounded px-2 py-0.5 font-medium"
                  style={{
                    background: rightTab === "presets" ? "var(--alba-accent-soft)" : "transparent",
                    color: rightTab === "presets" ? "var(--alba-accent)" : "var(--alba-muted)",
                  }}
                >
                  预设星图
                </button>
              </div>

              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={handleUndo}
                  disabled={undoStack.length === 0}
                  title="撤销 (Ctrl+Z)"
                  className="rounded p-1 disabled:opacity-30"
                  style={{ color: "var(--alba-muted)" }}
                >
                  <Undo2 size={13} />
                </button>
                <button
                  type="button"
                  onClick={handleRedo}
                  disabled={redoStack.length === 0}
                  title="重做 (Ctrl+Shift+Z)"
                  className="rounded p-1 disabled:opacity-30"
                  style={{ color: "var(--alba-muted)" }}
                >
                  <Redo2 size={13} />
                </button>
                <button
                  type="button"
                  onClick={() => {
                    commitRecipe(() => ({ ...DEFAULT_RECIPE }), true);
                    flashToast("已重置全部滑块");
                  }}
                  title="归零全部参数"
                  className="rounded p-1"
                  style={{ color: "var(--alba-muted)" }}
                >
                  <RotateCcw size={13} />
                </button>
              </div>
            </div>

            <div className="flex-1 space-y-3 overflow-y-auto px-3 py-2.5">
              {rightTab === "develop" ? (
                <>
                  {/* 实时直方图与分通道高光溢出指示 */}
                  <HistogramPanel
                    stats={histogramStats}
                    showClipping={showClipping}
                    onToggleClipping={() => setShowClipping((v) => !v)}
                  />

                  {/* 白平衡与色彩温度 */}
                  <section>
                    <div
                      className="mb-1 text-[10px] font-semibold tracking-wider uppercase"
                      style={{ color: "var(--alba-subtle)" }}
                    >
                      白平衡 · 相对偏移
                    </div>
                    <DevelopSlider
                      label="色温 Temp"
                      value={effectiveRecipe.tempOffset}
                      min={-100}
                      max={100}
                      step={1}
                      trackGradient="linear-gradient(90deg, #4f86c6 0%, #7d7d84 50%, #e0a354 100%)"
                      onChange={(v) => handlePatchRecipe({ tempOffset: v })}
                    />
                    <DevelopSlider
                      label="色调 Tint"
                      value={effectiveRecipe.tintOffset}
                      min={-100}
                      max={100}
                      step={1}
                      trackGradient="linear-gradient(90deg, #4ba86a 0%, #7d7d84 50%, #c864b4 100%)"
                      onChange={(v) => handlePatchRecipe({ tintOffset: v })}
                    />
                  </section>

                  {/* 场景线性影调 */}
                  <section
                    className="border-t pt-2.5"
                    style={{ borderColor: "var(--alba-border)" }}
                  >
                    <div
                      className="mb-1 flex items-center justify-between text-[10px] font-semibold tracking-wider uppercase"
                      style={{ color: "var(--alba-subtle)" }}
                    >
                      <span>光影 · Linear Rec.2020</span>
                      <span className="font-normal normal-case">Shift 0.1× · 双击归零</span>
                    </div>
                    <DevelopSlider
                      label="曝光 Exposure"
                      value={effectiveRecipe.exposureEv}
                      min={-4}
                      max={4}
                      step={0.05}
                      precision={2}
                      unit=" EV"
                      onChange={(v) => handlePatchRecipe({ exposureEv: v })}
                    />
                    <DevelopSlider
                      label="对比度 Contrast"
                      value={effectiveRecipe.contrast}
                      min={-100}
                      max={100}
                      onChange={(v) => handlePatchRecipe({ contrast: v })}
                    />
                    <DevelopSlider
                      label="高光 Highlights"
                      value={effectiveRecipe.highlights}
                      min={-100}
                      max={100}
                      onChange={(v) => handlePatchRecipe({ highlights: v })}
                    />
                    <DevelopSlider
                      label="阴影 Shadows"
                      value={effectiveRecipe.shadows}
                      min={-100}
                      max={100}
                      onChange={(v) => handlePatchRecipe({ shadows: v })}
                    />
                    <DevelopSlider
                      label="白色色阶 Whites"
                      value={effectiveRecipe.whites}
                      min={-100}
                      max={100}
                      onChange={(v) => handlePatchRecipe({ whites: v })}
                    />
                    <DevelopSlider
                      label="黑色色阶 Blacks"
                      value={effectiveRecipe.blacks}
                      min={-100}
                      max={100}
                      onChange={(v) => handlePatchRecipe({ blacks: v })}
                    />
                  </section>

                  {/* OkLCh 色彩与解析式色调映射 */}
                  <section
                    className="border-t pt-2.5"
                    style={{ borderColor: "var(--alba-border)" }}
                  >
                    <div
                      className="mb-1 text-[10px] font-semibold tracking-wider uppercase"
                      style={{ color: "var(--alba-subtle)" }}
                    >
                      OkLCh 感知色彩 & 色调映射
                    </div>
                    <DevelopSlider
                      label="自然饱和度 Vibrance"
                      value={effectiveRecipe.vibrance}
                      min={-100}
                      max={100}
                      onChange={(v) => handlePatchRecipe({ vibrance: v })}
                    />
                    <DevelopSlider
                      label="饱和度 Saturation"
                      value={effectiveRecipe.saturation}
                      min={-100}
                      max={100}
                      onChange={(v) => handlePatchRecipe({ saturation: v })}
                    />

                    <div className="mt-2">
                      <div className="mb-1 text-[10px]" style={{ color: "var(--alba-muted)" }}>
                        末端色调映射（Tone Mapper）
                      </div>
                      <div className="grid grid-cols-4 gap-1">
                        {(["agx", "sigmoid", "filmic", "neutral"] as ToneMapperMode[]).map((tm) => (
                          <button
                            key={tm}
                            type="button"
                            onClick={() => handlePatchRecipe({ toneMapper: tm })}
                            className="rounded border py-1 text-[10px] font-medium uppercase"
                            style={{
                              background:
                                effectiveRecipe.toneMapper === tm
                                  ? "var(--alba-accent-soft)"
                                  : "var(--alba-surface)",
                              borderColor:
                                effectiveRecipe.toneMapper === tm
                                  ? "var(--alba-accent)"
                                  : "var(--alba-border)",
                              color:
                                effectiveRecipe.toneMapper === tm
                                  ? "var(--alba-accent)"
                                  : "var(--alba-muted)",
                            }}
                          >
                            {tm}
                          </button>
                        ))}
                      </div>
                    </div>
                  </section>

                  {/* 外观层 3D LUT（Identity-Residual 强度混合） */}
                  <section
                    className="border-t pt-2.5"
                    style={{ borderColor: "var(--alba-border)" }}
                  >
                    <div
                      className="mb-1.5 text-[10px] font-semibold tracking-wider uppercase"
                      style={{ color: "var(--alba-subtle)" }}
                    >
                      3D LUT 外观层（17³ GPU 三线性）
                    </div>
                    <select
                      value={effectiveRecipe.lutId}
                      onChange={(e) => {
                        const lutId = e.target.value as LutPresetId;
                        handlePatchRecipe({
                          lutId,
                          lutStrength:
                            lutId === "none"
                              ? 0
                              : effectiveRecipe.lutStrength === 0
                                ? 55
                                : effectiveRecipe.lutStrength,
                        });
                      }}
                      className="mb-1.5 w-full rounded border px-2 py-1 text-[11px] outline-none"
                      style={{
                        background: "var(--alba-surface)",
                        borderColor: "var(--alba-border)",
                        color: "var(--alba-text)",
                      }}
                    >
                      <option value="none">无 LUT（直通）</option>
                      <option value="alpine-dawn">Alpine Dawn · 晨曦雪峰</option>
                      <option value="kodak-2383">Kodak 2383 · 经典电影印片</option>
                      <option value="classic-chrome">Classic Chrome · 纪实低饱和</option>
                      <option value="velvia-deep">Velvia Deep · 浓郁反转片</option>
                      <option value="leica-mono">Leica Monochrom · 银盐黑白</option>
                    </select>
                    <DevelopSlider
                      label="LUT 混合强度"
                      value={effectiveRecipe.lutStrength}
                      min={0}
                      max={100}
                      unit="%"
                      onChange={(v) => handlePatchRecipe({ lutStrength: v })}
                    />
                  </section>
                </>
              ) : (
                <OpticalGeneMap
                  compact
                  presets={presets}
                  currentRecipe={activeBranch.recipe}
                  onPreviewDelta={(d, lbl) => {
                    setPreviewDelta(d);
                    setPreviewLabel(lbl ?? null);
                  }}
                  onApplyPreset={(preset) => {
                    commitRecipe((prev) => ({ ...prev, ...preset.delta }), true);
                    setPreviewDelta(null);
                    setPreviewLabel(null);
                    flashToast(`已应用预设：${preset.name}`);
                  }}
                  onCreatePreset={(name) => {
                    const newGene: PresetGene = {
                      id: `gene-custom-${Date.now()}`,
                      name,
                      sourceKind: "custom",
                      warmth: Math.max(-1, Math.min(1, activeBranch.recipe.tempOffset / 50)),
                      contrastAxis: Math.max(-1, Math.min(1, activeBranch.recipe.contrast / 50)),
                      category: "自建",
                      delta: { ...activeBranch.recipe },
                      trashedAt: null,
                    };
                    setPresets((prev) => [newGene, ...prev]);
                    flashToast(`已保存预设（允许重名）：${name}`);
                  }}
                  onTrashPreset={(id) =>
                    setPresets((prev) =>
                      prev.map((p) =>
                        p.id === id ? { ...p, trashedAt: new Date().toISOString() } : p,
                      ),
                    )
                  }
                  onRestorePreset={(id) =>
                    setPresets((prev) =>
                      prev.map((p) => (p.id === id ? { ...p, trashedAt: null } : p)),
                    )
                  }
                />
              )}
            </div>
          </aside>
        )}

        {/* ── 最右侧可折叠「云端大模型暗房协作者」一等抽屉 ── */}
        <AiCollaboratorDrawer
          open={aiDrawerOpen}
          config={llmConfig}
          steps={aiSteps}
          chat={aiChat}
          branches={activePhoto.branches}
          activeBranchId={activePhoto.activeBranchId}
          batchJobs={batchJobs}
          sandbox={sandbox}
          onClose={() => setAiDrawerOpen(false)}
          onConfigChange={setLlmConfig}
          onToggleStep={(stepId) => {
            const next = aiSteps.map((s) =>
              s.id === stepId ? { ...s, enabled: !s.enabled } : s,
            );
            applyStepsToActiveRecipe(next);
          }}
          onStepStrengthChange={(stepId, strength) => {
            const next = aiSteps.map((s) =>
              s.id === stepId ? { ...s, strength } : s,
            );
            applyStepsToActiveRecipe(next);
          }}
          onSendPrompt={handleSendAiPrompt}
          onSelectBranch={(branchId) => {
            setPhotos((ps) =>
              ps.map((p) =>
                p.id === activePhoto.id ? { ...p, activeBranchId: branchId } : p,
              ),
            );
          }}
          onForkBranch={(label) => handleForkBranch(label)}
          onToggleJobStatus={(jobId) =>
            setBatchJobs((jobs) =>
              jobs.map((j) =>
                j.id === jobId
                  ? { ...j, status: j.status === "running" ? "paused" : "running" }
                  : j,
              ),
            )
          }
          onAddBatchJob={(name, goal) => {
            const slot =
              llmConfig.roleSlots.find((s) => s.slotId === llmConfig.activeSlotId) ??
              llmConfig.roleSlots[0];
            setBatchJobs((jobs) => [
              {
                id: `job-${Date.now()}`,
                batchName: name,
                totalPhotos: 24,
                completedPhotos: 0,
                status: "running",
                modelLabel: `${slot.provider} · ${slot.model}`,
                concurrency: 3,
                checkpointId: "sqlite-wal#ckpt-000",
                goalSummary: goal,
              },
              ...jobs,
            ]);
            flashToast(`已加入后台静默托管队列：${name}`);
          }}
          onSandboxChange={(next) => {
            setSandbox(next);
            flashToast(
              next.sandboxEnabled
                ? "已开启品味沙盒：隔离个人历史惯性自由探索"
                : "已关闭品味沙盒：恢复个人品味与灵感混配",
            );
          }}
        />
      </div>

      {/* Ctrl+K 全局命令面板 */}
      <CommandPalette
        open={paletteOpen}
        commands={paletteCommands}
        onClose={() => setPaletteOpen(false)}
      />

      {/* 自动更新、DX12 着色器校验与一键反馈弹窗 */}
      <FeedbackUpdaterModal
        open={feedbackOpen}
        telemetry={telemetry}
        recipe={effectiveRecipe}
        onClose={() => setFeedbackOpen(false)}
      />
    </div>
  );
};

export default App;
