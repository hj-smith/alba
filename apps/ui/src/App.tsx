import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Bot,
  CheckSquare,
  Columns2,
  Command,
  Crop,
  Crosshair,
  Download,
  Eraser,
  Eye,
  FlaskConical,
  Gauge,
  Grid2x2,
  Layers,
  LayoutGrid,
  MessageSquarePlus,
  Moon,
  PanelLeft,
  Redo2,
  RotateCcw,
  ShieldCheck,
  SlidersHorizontal,
  Smartphone,
  Sparkles,
  Square,
  Sun,
  Undo2,
  Wand2,
  ZoomIn,
} from "lucide-react";
import {
  computeHistogramFromScene,
  UNIFORM_BYTE_SIZE,
} from "./canvas/WebGpuCanvas";
import {
  getOrCreateScene,
  loadImageUrlAsScene,
  MAX_LINEAR_F16_SCENES,
  type GeneratedScene,
} from "./canvas/syntheticAssets";
import {
  analyzeSoftProofGamut,
  clearSavedSessionWalEntry,
  findMatchingWalEntries,
  makeWalEntryKey,
  normalizeAssetPathKey,
  readSessionWalV3,
  upsertSessionWalEntry,
  type SessionWalStoreV3,
  type WalBranchEntry,
} from "./lib/recipePreviewRenderer";
import {
  buildDiffStoryboardStep,
  deepCloneRecipe,
  isBranchStateModified,
  synthesizeStoryboardRecipe,
  type UserTasteVote,
} from "./lib/storyboardEngine";
import {
  albaBridge,
  type BatchJobDto,
  type DarkroomBaseDto,
  type PendingInspirationDto,
  type ScannedAssetDto,
} from "./lib/tauriBridge";
import { isToneCurveIdentity } from "./lib/toneCurveMath";
import {
  GlassButton,
  GlassButtonGroup,
  GlassButtonGroupItem,
  GlassButtonGroupSeparator,
  GlassTabs,
} from "@/components/liquid-glass";
import { AlbaGlassTabs } from "./components/AlbaGlassPrimitives";
import { AccordionSection } from "./components/AccordionSection";
import { AiCollaboratorDrawer } from "./components/AiCollaboratorDrawer";
import { ColorGradingWheels } from "./components/ColorGradingWheels";
import { CommandPalette, type PaletteCommand } from "./components/CommandPalette";
import { isAllowedCodexImageModelName } from "./lib/codexImageModels";
import { CreativeStudioModal } from "./components/CreativeStudioModal";
import { CropTransformPanel } from "./components/CropTransformPanel";
import { DevelopSlider } from "./components/DevelopSlider";
import { ExportDialogModal } from "./components/ExportDialogModal";
import { FeedbackUpdaterModal } from "./components/FeedbackUpdaterModal";
import { GpuViewport, type CanvasBlobExporter } from "./components/GpuViewport";
import { HistogramPanel } from "./components/HistogramPanel";
import { HslMixerPanel } from "./components/HslMixerPanel";
import { HyperLabModal } from "./components/HyperLabModal";
import { InstantModePanel } from "./components/InstantModePanel";
import { LeftGallerySidebar } from "./components/LeftGallerySidebar";
import { MaskManagerPanel } from "./components/MaskManagerPanel";
import { MobileSyncModal } from "./components/MobileSyncModal";
import { OpticalGeneMap } from "./components/OpticalGeneMap";
import { SpotHealPanel } from "./components/SpotHealPanel";
import { ToneCurveEditor } from "./components/ToneCurveEditor";
import {
  DEMO_ALBUM_ID,
  DEMO_SAMPLE_STORYBOARD_STEPS,
  INITIAL_ALBUMS,
  INITIAL_LLM_CONFIG,
  INITIAL_PHOTOS,
  INITIAL_PRESET_GENES,
  INITIAL_TASTE_SANDBOX,
} from "./data/initialData";
import {
  cloneDefaultRecipe,
  DEFAULT_COLOR_GRADING,
  DEFAULT_DETAIL,
  DEFAULT_EFFECTS,
  DEFAULT_HSL,
  DEFAULT_MASK_ADJUSTMENTS,
  DEFAULT_RECIPE,
  DEFAULT_TONE_CURVE,
  hasActiveOpticalLab,
  HSL_COLOR_ORDER,
  normalizeOpticalLab,
  normalizeRecipe,
  type AiChatEntry,
  type AiProgramSpec,
  type AiWhiteboxStep,
  type AlbumItem,
  type BatchQueueJob,
  type CanvasAiPin,
  type CanvasTelemetry,
  type DarkroomToolMode,
  type DevelopRecipe,
  type LlmCollaboratorConfig,
  type LocalMaskLayer,
  type LoupeState,
  type LutPresetId,
  type OpticalLabConfig,
  type PhotoAsset,
  type PhotoFlag,
  type PresetGene,
  type RecipeBranch,
  type SoftProofSpace,
  type SpotHealMode,
  type TasteSandboxConfig,
  type ThemeMode,
  type ToneMapperMode,
  type ViewMode,
  type ViewportTransform,
  type WorkspaceMode,
} from "./types/alba";

const INITIAL_TELEMETRY: CanvasTelemetry = {
  backend: "initializing",
  fallbackReason: null,
  adapterName: "探测中…",
  shaderF16: false,
  shaderArithmeticPrecision: "f32",
  maxBufferSizeMB: 0,
  uniformBytes: UNIFORM_BYTE_SIZE,
  fps: null,
  fpsSampleCount: 0,
  frameP50Ms: 0,
  frameP95Ms: 0,
  submitP50Ms: 0,
  submitP95Ms: 0,
  presentIntervalMs: null,
  presentP95Ms: null,
  frameCount: 0,
  imageWidth: 1600,
  imageHeight: 1066,
};

const RECENT_FOLDERS_STORAGE_KEY = "alba_recent_folders_v1";
const USER_TASTE_STORAGE_KEY = "alba_user_taste_v1";
const PANEL_LAYOUT_STORAGE_KEY = "alba_panel_layout_v1";

interface PersistedPanelLayout {
  leftOpen: boolean;
  rightDevelopOpen: boolean;
  aiDrawerOpen: boolean;
}

function readPersistedPanelLayout(): PersistedPanelLayout | null {
  try {
    const raw = localStorage.getItem(PANEL_LAYOUT_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<PersistedPanelLayout>;
    if (!parsed || typeof parsed !== "object") return null;
    return {
      leftOpen: typeof parsed.leftOpen === "boolean" ? parsed.leftOpen : true,
      rightDevelopOpen: typeof parsed.rightDevelopOpen === "boolean" ? parsed.rightDevelopOpen : true,
      aiDrawerOpen: typeof parsed.aiDrawerOpen === "boolean" ? parsed.aiDrawerOpen : true,
    };
  } catch {
    return null;
  }
}

function writePersistedPanelLayout(layout: PersistedPanelLayout): void {
  try {
    localStorage.setItem(PANEL_LAYOUT_STORAGE_KEY, JSON.stringify(layout));
  } catch {
    // 忽略本地存储配额错误
  }
}

interface BranchHistorySnapshot {
  recipe: DevelopRecipe;
  opticalLab?: OpticalLabConfig;
  aiProgram?: AiProgramSpec;
  pins: CanvasAiPin[];
  storyboardBaseline: DevelopRecipe;
  storyboardSteps: AiWhiteboxStep[];
  storyboardIndex: number;
}

interface BranchSaveJob {
  queueKey: string;
  saveWKey: string;
  savedPhotoId: string;
  savedBranchId: string;
  savedBranchLabel: string;
  filePath: string;
  assetId: string;
  label: string;
  recipe: DevelopRecipe;
  extra: {
    branchId: string;
    parentId: string | null;
    opticalLab: OpticalLabConfig | null;
    aiProgram: AiProgramSpec | null;
    baselineOpticalLab: OpticalLabConfig | null;
    baselineAiProgram: AiProgramSpec | null;
    storyboardSteps: AiWhiteboxStep[];
    storyboardIndex: number;
    clearOpticalLab: boolean;
    clearAiProgram: boolean;
    clearStoryboardSteps: boolean;
    clientSessionId: string;
    clientWriteSeq: number;
    expectedBranchRevision: number;
  };
  sentDirtySeq: number;
  snapshotPhoto: PhotoAsset;
  snapshotBranch: RecipeBranch;
}

interface PersistedUserTaste {
  votes: Record<string, UserTasteVote>;
  adoptedStyleIds: string[];
}

function readPersistedUserTaste(): PersistedUserTaste {
  try {
    const raw = localStorage.getItem(USER_TASTE_STORAGE_KEY);
    if (!raw) return { votes: {}, adoptedStyleIds: [] };
    const parsed = JSON.parse(raw) as Partial<PersistedUserTaste>;
    return {
      votes: parsed && parsed.votes && typeof parsed.votes === "object" ? parsed.votes : {},
      adoptedStyleIds: Array.isArray(parsed?.adoptedStyleIds)
        ? parsed.adoptedStyleIds.filter((x): x is string => typeof x === "string")
        : [],
    };
  } catch {
    return { votes: {}, adoptedStyleIds: [] };
  }
}

function writePersistedUserTaste(data: PersistedUserTaste): void {
  try {
    localStorage.setItem(USER_TASTE_STORAGE_KEY, JSON.stringify(data));
  } catch {
    // 忽略本地存储配额错误
  }
}

function decodeBase64ToUint16Array(b64: string): Uint16Array | null {
  try {
    const bin = window.atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) {
      bytes[i] = bin.charCodeAt(i);
    }
    if (bytes.byteLength % 2 !== 0) return null;
    return new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2);
  } catch {
    return null;
  }
}

async function loadDarkroomBaseAsScene(dto: DarkroomBaseDto): Promise<GeneratedScene | null> {
  const isLinear = Boolean(dto.isLinearRec2020 ?? dto.is_linear_rec2020);
  const b64 = dto.linearRgba16fB64 ?? dto.linear_rgba16f_b64;
  const linearUrl = dto.linearProxyUrl ?? dto.linear_proxy_url;

  let baseScene: GeneratedScene | null = null;
  if (dto.data_url) {
    baseScene = await loadImageUrlAsScene(dto.data_url);
  }

  if (isLinear && dto.width > 0 && dto.height > 0) {
    let f16Data: Uint16Array | null = null;
    if (b64) {
      f16Data = decodeBase64ToUint16Array(b64);
    } else if (linearUrl) {
      try {
        const resp = await fetch(linearUrl);
        if (resp.ok) {
          const ab = await resp.arrayBuffer();
          if (ab.byteLength >= dto.width * dto.height * 8) {
            f16Data = new Uint16Array(ab);
          }
        }
      } catch {
        // 线性代理 URL 不可达时无缝回退 data_url
      }
    }
    if (f16Data && f16Data.length >= dto.width * dto.height * 4) {
      if (baseScene) {
        return {
          ...baseScene,
          width: dto.width,
          height: dto.height,
          isLinearRec2020: true,
          linearRgba16f: f16Data,
          sceneRevision: `${baseScene.sceneRevision}-lin16f`,
        };
      }
      const c = document.createElement("canvas");
      c.width = dto.width;
      c.height = dto.height;
      const smallWidth = 160;
      const smallHeight = Math.max(1, Math.round((dto.height / dto.width) * smallWidth));
      return {
        width: dto.width,
        height: dto.height,
        canvas: c,
        dataUrl: "",
        smallPixels: new Uint8ClampedArray(smallWidth * smallHeight * 4),
        smallWidth,
        smallHeight,
        sceneRevision: `lin16f-${dto.width}x${dto.height}-${Date.now()}`,
        isLinearRec2020: true,
        linearRgba16f: f16Data,
      };
    }
  }
  return baseScene;
}

function collectScanErrors(raw: unknown): { items: ScannedAssetDto[]; errors: string[] } {
  const errors: string[] = [];
  let items: ScannedAssetDto[] = [];
  if (Array.isArray(raw)) {
    items = raw as ScannedAssetDto[];
  } else if (raw && typeof raw === "object") {
    const obj = raw as Record<string, unknown>;
    if (Array.isArray(obj.assets)) items = obj.assets as ScannedAssetDto[];
    if (Array.isArray(obj.load_errors)) {
      errors.push(...obj.load_errors.filter((x): x is string => typeof x === "string"));
    }
    if (Array.isArray(obj.sidecar_errors)) {
      errors.push(...obj.sidecar_errors.filter((x): x is string => typeof x === "string"));
    }
  }
  for (const item of items) {
    if (Array.isArray(item.load_errors)) errors.push(...item.load_errors);
    if (Array.isArray(item.sidecar_errors)) errors.push(...item.sidecar_errors);
    if (item.load_error) errors.push(`${item.filename}: ${item.load_error}`);
    if (item.sidecar_error) errors.push(`${item.filename} 修图方案: ${item.sidecar_error}`);
  }
  return { items, errors: Array.from(new Set(errors)) };
}

function mapBatchJobDto(job: BatchJobDto): BatchQueueJob {
  return {
    id: job.id,
    batchName: job.batch_name,
    totalPhotos: job.total_photos,
    completedPhotos: job.completed_photos,
    failedPhotos: job.failed_photos,
    status: job.status,
    modelLabel: job.model_label,
    concurrency: job.concurrency,
    checkpointId: job.checkpoint_id,
    goalSummary: job.goal_summary,
    lastError: job.last_error ?? null,
  };
}

function clampStoryboardIndex(index: number | null | undefined, stepCount: number): number {
  if (stepCount <= 0) return 0;
  if (typeof index !== "number" || !Number.isFinite(index)) return stepCount;
  return Math.max(0, Math.min(stepCount, Math.round(index)));
}

function opticalLabDiffers(a?: OpticalLabConfig, b?: OpticalLabConfig): boolean {
  const na = hasActiveOpticalLab(a) ? normalizeOpticalLab(a) : undefined;
  const nb = hasActiveOpticalLab(b) ? normalizeOpticalLab(b) : undefined;
  if (!na && !nb) return false;
  if (!na || !nb) return true;
  return JSON.stringify(na) !== JSON.stringify(nb);
}

function aiProgramDiffers(a?: AiProgramSpec, b?: AiProgramSpec): boolean {
  const na = a && Object.keys(a).length > 0 ? a : undefined;
  const nb = b && Object.keys(b).length > 0 ? b : undefined;
  if (!na && !nb) return false;
  if (!na || !nb) return true;
  return JSON.stringify(na) !== JSON.stringify(nb);
}

function reconcileStoryboardTail(
  baseSteps: AiWhiteboxStep[],
  baseRecipe: DevelopRecipe,
  baseExtras: { opticalLab?: OpticalLabConfig; aiProgram?: AiProgramSpec } | undefined,
  targetRecipe: DevelopRecipe,
  targetOpticalLab: OpticalLabConfig | undefined,
  targetAiProgram: AiProgramSpec | undefined,
  rawIndex: number | null | undefined,
  opts?: {
    forceReconcileWhenEmpty?: boolean;
    preferredStepMeta?: AiWhiteboxStep;
    labelPrefix?: string;
    timestamp?: string;
  },
): {
  steps: AiWhiteboxStep[];
  index: number;
  baseline: DevelopRecipe;
  appended: boolean;
} {
  const clampedIdx = clampStoryboardIndex(rawIndex, baseSteps.length);
  const normBase = deepCloneRecipe(baseRecipe);
  const normTarget = normalizeRecipe(targetRecipe);

  if (baseSteps.length === 0 && !opts?.forceReconcileWhenEmpty) {
    return { steps: baseSteps, index: 0, baseline: normBase, appended: false };
  }

  // 若游标位于故事线中间，且该游标处合成结果已与当前配方一致，保留用户暂停位置
  if (baseSteps.length > 0 && clampedIdx < baseSteps.length) {
    const synthAtCursor = synthesizeStoryboardRecipe(normBase, baseSteps, clampedIdx, baseExtras);
    const cursorOptDiff = opticalLabDiffers(synthAtCursor.opticalLab, targetOpticalLab);
    const cursorAiDiff = aiProgramDiffers(synthAtCursor.aiProgram, targetAiProgram);
    const cursorDiff = buildDiffStoryboardStep(synthAtCursor.recipe, normTarget, {
      author: "human",
      opticalLabSnapshot: cursorOptDiff ? normalizeOpticalLab(targetOpticalLab) : undefined,
      aiProgramSnapshot: cursorAiDiff ? (targetAiProgram ?? {}) : undefined,
    });
    if (!cursorDiff) {
      return { steps: baseSteps, index: clampedIdx, baseline: normBase, appended: false };
    }
  }

  const synthEnd =
    baseSteps.length > 0
      ? synthesizeStoryboardRecipe(normBase, baseSteps, baseSteps.length, baseExtras)
      : {
          recipe: deepCloneRecipe(normBase),
          opticalLab: baseExtras?.opticalLab ? normalizeOpticalLab(baseExtras.opticalLab) : undefined,
          aiProgram: baseExtras?.aiProgram,
          hasOpticalSteps: false,
          hasAiProgramSteps: false,
        };

  const optDiff = opticalLabDiffers(synthEnd.opticalLab, targetOpticalLab);
  const aiDiff = aiProgramDiffers(synthEnd.aiProgram, targetAiProgram);
  const diffStep = buildDiffStoryboardStep(synthEnd.recipe, normTarget, {
    author: opts?.preferredStepMeta?.author ?? "human",
    timestamp: opts?.preferredStepMeta?.timestamp ?? opts?.timestamp,
    opticalLabSnapshot: optDiff ? normalizeOpticalLab(targetOpticalLab) : undefined,
    aiProgramSnapshot: aiDiff ? (targetAiProgram ?? {}) : undefined,
  });

  if (!diffStep) {
    return { steps: baseSteps, index: baseSteps.length, baseline: normBase, appended: false };
  }

  const pref = opts?.preferredStepMeta;
  const canReusePreferred =
    Boolean(pref) &&
    !baseSteps.some((s) => s.id === pref!.id) &&
    JSON.stringify(diffStep.delta) === JSON.stringify(pref!.delta);

  const finalStep: AiWhiteboxStep = canReusePreferred && pref
    ? {
        ...diffStep,
        id: pref.id,
        label: pref.label,
        reason: pref.reason,
        author: pref.author ?? diffStep.author,
        modelName: pref.modelName,
        toolName: pref.toolName,
        timestamp: pref.timestamp ?? diffStep.timestamp,
      }
    : {
        ...diffStep,
        label: opts?.labelPrefix ? `${opts.labelPrefix}${diffStep.label}` : diffStep.label,
      };

  const nextSteps = [...baseSteps, finalStep];
  return {
    steps: nextSteps,
    index: nextSteps.length,
    baseline: normBase,
    appended: true,
  };
}

function buildAssetFromScannedDto(
  item: ScannedAssetDto,
  albumId: string,
  clock: string,
): {
  asset: PhotoAsset;
  restoredSteps: Record<string, AiWhiteboxStep[]>;
  restoredBaselines: Record<string, DevelopRecipe>;
  restoredIndices: Record<string, number>;
  restoredBaseExtras: Record<string, { opticalLab?: OpticalLabConfig; aiProgram?: AiProgramSpec }>;
} {
  const restoredSteps: Record<string, AiWhiteboxStep[]> = {};
  const restoredBaselines: Record<string, DevelopRecipe> = {};
  const restoredIndices: Record<string, number> = {};
  const restoredBaseExtras: Record<string, { opticalLab?: OpticalLabConfig; aiProgram?: AiProgramSpec }> = {};
  const ext = item.format.toUpperCase();
  const format: PhotoAsset["format"] =
    ext === "DNG" ? "DNG" : ext === "NEF" ? "NEF" : "JPG";

  let branches: RecipeBranch[];
  let activeBranchId: string;

  if (Array.isArray(item.saved_branches) && item.saved_branches.length > 0) {
    branches = item.saved_branches.map((sb) => {
      const rawSteps: AiWhiteboxStep[] | undefined = Array.isArray(sb.storyboard_steps)
        ? sb.storyboard_steps.map((s) => ({
            ...s,
            baseSnapshot: s.baseSnapshot ? normalizeRecipe(s.baseSnapshot) : undefined,
            snapshot: s.snapshot ? normalizeRecipe(s.snapshot) : undefined,
          }))
        : undefined;
      const branchRecipe = normalizeRecipe(sb.recipe);
      const inferredBase =
        rawSteps && rawSteps.length > 0
          ? rawSteps[0].baseSnapshot
            ? normalizeRecipe(rawSteps[0].baseSnapshot)
            : cloneDefaultRecipe()
          : deepCloneRecipe(branchRecipe);
      const opt = sb.optical_lab ? normalizeOpticalLab(sb.optical_lab) : undefined;
      const aiProg = sb.ai_program ?? undefined;
      const baseOpt = sb.baseline_optical_lab
        ? normalizeOpticalLab(sb.baseline_optical_lab)
        : !rawSteps?.some((s) => Boolean(s.opticalLabSnapshot)) && hasActiveOpticalLab(opt)
          ? opt
          : undefined;
      const baseAi =
        sb.baseline_ai_program ??
        (!rawSteps?.some((s) => Boolean(s.aiProgramSnapshot)) && aiProg && Object.keys(aiProg).length > 0
          ? aiProg
          : undefined);
      let steps = rawSteps;
      let restoredIdx = clampStoryboardIndex(sb.storyboard_index, rawSteps ? rawSteps.length : 0);
      if (rawSteps && rawSteps.length > 0) {
        const reconciled = reconcileStoryboardTail(
          rawSteps,
          inferredBase,
          { opticalLab: baseOpt, aiProgram: baseAi },
          branchRecipe,
          opt,
          aiProg,
          sb.storyboard_index,
          { labelPrefix: "恢复修图方案 · ", timestamp: clock },
        );
        steps = reconciled.steps;
        restoredIdx = reconciled.index;
      }
      const br: RecipeBranch = {
        id: sb.id,
        parentId: sb.parent_id ?? null,
        label: sb.label || "已保存版本",
        author: sb.author ?? "human",
        modelName: sb.model_name ?? undefined,
        createdAt: sb.created_at || clock,
        recipe: branchRecipe,
        opticalLab: opt,
        aiProgram: aiProg,
        baselineOpticalLab: baseOpt,
        baselineAiProgram: baseAi,
        storyboardBaseline: inferredBase,
        storyboardSteps: steps,
        storyboardIndex: restoredIdx,
        diskBranchRevision:
          typeof sb.branch_revision === "number" && Number.isFinite(sb.branch_revision) && sb.branch_revision >= 0
            ? sb.branch_revision
            : 0,
      };
      const bKey = `${item.asset_id}::${br.id}`;
      if (steps && steps.length > 0) {
        restoredSteps[bKey] = steps;
        restoredBaselines[bKey] = inferredBase;
        restoredIndices[bKey] = restoredIdx;
      }
      if (baseOpt || baseAi) {
        restoredBaseExtras[bKey] = { opticalLab: baseOpt, aiProgram: baseAi };
      }
      return br;
    });
    activeBranchId =
      item.saved_active_branch_id && branches.some((b) => b.id === item.saved_active_branch_id)
        ? item.saved_active_branch_id
        : branches[0].id;
  } else {
    const branchId = `br-${item.asset_id.slice(0, 12)}-root`;
    activeBranchId = branchId;
    branches = [
      {
        id: branchId,
        parentId: null,
        label: "原片直出",
        author: "human",
        createdAt: clock,
        recipe: cloneDefaultRecipe(),
        diskBranchRevision: 0,
      },
    ];
  }

  const defaultFlag: PhotoFlag =
    item.saved_flag ??
    (item.cull_pick === "pick"
      ? "pick"
      : item.cull_pick === "reject"
        ? "reject"
        : "none");

  const asset: PhotoAsset = {
    id: item.asset_id,
    filename: item.filename,
    format,
    camera: item.camera || "RAW Camera",
    lens: item.lens || "Native Lens",
    megapixels: `${((item.width * item.height) / 1e6).toFixed(1)} MP`,
    exifSummary: `${item.width}×${item.height} · ISO ${item.iso ?? "-"}${item.cull_score != null ? ` · 选片 ${item.cull_score.toFixed(2)}` : ""}`,
    sceneKind: "alpine-sunrise",
    customImageUrl: item.preview_data_url ?? undefined,
    filePath: item.file_path,
    cullScore: typeof item.cull_score === "number" ? item.cull_score : null,
    rating: typeof item.saved_rating === "number" ? item.saved_rating : 0,
    flag: defaultFlag,
    albumId,
    trashedAt: null,
    activeBranchId,
    branches,
  };

  return { asset, restoredSteps, restoredBaselines, restoredIndices, restoredBaseExtras };
}

type SectionKey =
  | "basic"
  | "curve"
  | "hsl"
  | "grading"
  | "detail"
  | "effects"
  | "look";

function nowClock(): string {
  const d = new Date();
  return `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`;
}

function mergeDelta(base: DevelopRecipe, delta: Partial<DevelopRecipe> | null): DevelopRecipe {
  if (!delta) return base;
  return normalizeRecipe({ ...base, ...delta });
}

const SOFT_PROOF_ORDER: SoftProofSpace[] = [
  "off",
  "srgb",
  "display-p3",
  "adobe-rgb",
  "fine-art-paper",
];

export const App: React.FC = () => {
  // ── 视觉主题（ISO 3664 昼夜双中性灰，B 键一键切换）与三态自适应工作台 ──
  const [theme, setTheme] = useState<ThemeMode>("night");
  const [viewMode, setViewMode] = useState<ViewMode>("darkroom");
  const [workspaceMode, setWorkspaceMode] = useState<WorkspaceMode>("pro");

  // ── 面板与专业暗房工具模式（宽屏记忆用户偏好；小窗 <=1180px 优先折叠两侧保证画布充裕） ──
  const [isCompactWindow, setIsCompactWindow] = useState<boolean>(() =>
    typeof window !== "undefined" ? window.innerWidth <= 1180 : false,
  );
  const [leftOpen, setLeftOpen] = useState<boolean>(() => {
    if (typeof window !== "undefined" && window.innerWidth <= 1180) return false;
    return readPersistedPanelLayout()?.leftOpen ?? true;
  });
  const [rightDevelopOpen, setRightDevelopOpen] = useState<boolean>(
    () => readPersistedPanelLayout()?.rightDevelopOpen ?? true,
  );
  const [rightTab, setRightTab] = useState<"develop" | "presets">("develop");
  const [toolMode, setToolMode] = useState<DarkroomToolMode>("develop");
  const [openSections, setOpenSections] = useState<Record<SectionKey, boolean>>({
    basic: true,
    curve: false,
    hsl: false,
    grading: false,
    detail: false,
    effects: false,
    look: true,
  });

  // 局部蒙版 / 污点消除 / Pin-to-AI 落针交互状态（按 assetId::branchId 彻底隔离）
  const [showMaskOverlay, setShowMaskOverlay] = useState(false);
  const [selectedMaskId, setSelectedMaskId] = useState<string | null>(null);
  const [selectedSpotId, setSelectedSpotId] = useState<string | null>(null);
  const [spotBrushMode, setSpotBrushMode] = useState<SpotHealMode>("heal");
  const [spotBrushRadius, setSpotBrushRadius] = useState(0.032);
  const [spotBrushFeather, setSpotBrushFeather] = useState(45);
  const [spotBrushOpacity, setSpotBrushOpacity] = useState(100);
  const [pinsByBranch, setPinsByBranch] = useState<Record<string, CanvasAiPin[]>>({});
  const [selectedPinId, setSelectedPinId] = useState<string | null>(null);
  const [pinPopoverInTopBand, setPinPopoverInTopBand] = useState(false);

  // 实时软打样 & 超色域预警 (S)（含后端真实超色域警示叠图）
  const [softProofSpace, setSoftProofSpace] = useState<SoftProofSpace>("off");
  const [desktopSoftProofOog, setDesktopSoftProofOog] = useState<number | null>(null);
  const [desktopSoftProofWarningUrl, setDesktopSoftProofWarningUrl] = useState<string | null>(null);
  const softProofRevRef = useRef(0);
  const softProofBtnRef = useRef<HTMLButtonElement | null>(null);

  // 真实 RAW 暗房 2048px 线性底图升级状态 & 服务器烘焙直显层（绝不回写 customScenes 二次调色！）
  const [darkroomBaseLoading, setDarkroomBaseLoading] = useState(false);
  const [darkroomBaseDcpMap, setDarkroomBaseDcpMap] = useState<Record<string, string | null>>({});
  const darkroomBaseLoadedRef = useRef<Map<string, "sdr" | "linear16f">>(new Map());
  const f16LruOrderRef = useRef<string[]>([]);
  const previewStatusRef = useRef<Map<string, "loading" | "done" | "error">>(new Map());
  const previewInFlightCountRef = useRef(0);
  const isMountedRef = useRef(true);
  const [previewFailedIds, setPreviewFailedIds] = useState<Record<string, boolean>>({});
  const [scanErrorNotice, setScanErrorNotice] = useState<string[] | null>(null);
  const [bakedPreview, setBakedPreview] = useState<{
    photoId: string;
    url: string;
    label: string;
  } | null>(null);

  // 最近打开的真实目录记忆（重启不丢失）
  const [recentFolders, setRecentFolders] = useState<string[]>(() => {
    try {
      const raw = localStorage.getItem(RECENT_FOLDERS_STORAGE_KEY);
      const parsed = raw ? (JSON.parse(raw) as unknown) : [];
      return Array.isArray(parsed) ? parsed.filter((x): x is string => typeof x === "string") : [];
    } catch {
      return [];
    }
  });
  const startupRecentLoadedRef = useRef(false);

  // 个人真实品味样本与采纳记录（首次全新启动为 0，仅记录用户主动评分/标旗与风格采纳，持久化到 localStorage）
  const [userTasteVotes, setUserTasteVotes] = useState<Record<string, UserTasteVote>>(
    () => readPersistedUserTaste().votes,
  );
  const [adoptedStyleIds, setAdoptedStyleIds] = useState<string[]>(
    () => readPersistedUserTaste().adoptedStyleIds,
  );

  useEffect(() => {
    writePersistedUserTaste({ votes: userTasteVotes, adoptedStyleIds });
  }, [userTasteVotes, adoptedStyleIds]);

  // 手机端推送待套用灵感（实时轮询消费）
  const [pendingInspirations, setPendingInspirations] = useState<PendingInspirationDto[]>([]);

  // WAL v3 分支映射表守护状态（按 `${assetKey}::${branchId}` 独立持久，绝不因演示态启动覆盖真实未保存编辑）
  const [walSavedAt, setWalSavedAt] = useState<string>(() => nowClock());
  const [walStatus, setWalStatus] = useState<"ready" | "unavailable">("ready");
  const [walRestored, setWalRestored] = useState(false);
  const walSeqByBranchRef = useRef<Record<string, { dirtySeq: number; savedSeq: number }>>({});
  // R8-01：每分支串行写盘队列 + 本会话唯一 ID 与全局单调提交序号，杜绝同分支连续保存逆序覆盖
  const clientSessionIdRef = useRef<string>(
    `alba-ui-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`,
  );
  const clientWriteSeqRef = useRef<number>(0);
  // R9-01：按 `${assetId}::${branchId}` 记录已确认的最新磁盘分支修订号，防止旧扫描回退
  const diskRevisionByBranchRef = useRef<Record<string, number>>({});
  const branchSaveChainRef = useRef<Map<string, { inFlight: boolean; pending?: BranchSaveJob }>>(
    new Map(),
  );
  const inMemoryDirtyBranchesRef = useRef<Map<string, WalBranchEntry>>(new Map());
  const inMemoryLastActiveRef = useRef<{
    assetId: string | null;
    filePath: string | null;
    branchId: string | null;
  } | null>(null);
  const branchRevisionByKeyRef = useRef<Record<string, number>>({});
  const pendingWalStoreRef = useRef<SessionWalStoreV3 | null>(null);
  const walInitRef = useRef(false);
  const walFlushTimerRef = useRef<number | null>(null);

  // ── 抽屉与弹窗（宽屏记忆用户偏好；小窗 <=1180px 优先收起右侧 AI 抽屉保证画布充裕） ──
  const [aiDrawerOpen, setAiDrawerOpen] = useState<boolean>(() => {
    if (typeof window !== "undefined" && window.innerWidth <= 1180) return false;
    return readPersistedPanelLayout()?.aiDrawerOpen ?? true;
  });
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [feedbackOpen, setFeedbackOpen] = useState(false);
  const [syncModalOpen, setSyncModalOpen] = useState(false);
  const [exportModalOpen, setExportModalOpen] = useState(false);
  const [creativeModalOpen, setCreativeModalOpen] = useState(false);
  const [creativeInitialOp, setCreativeInitialOp] = useState<string | null>(null);
  const [studioExtraPaths, setStudioExtraPaths] = useState<string[]>([]);
  const [generatingCodexImage, setGeneratingCodexImage] = useState(false);
  const [hyperLabOpen, setHyperLabOpen] = useState(false);

  // 图库多选（计算摄影：HDR / 全景 / 堆栈降噪）
  const [selectedGalleryIds, setSelectedGalleryIds] = useState<string[]>([]);

  // 画布实时成片导出回调句柄
  const canvasExporterRef = useRef<CanvasBlobExporter | null>(null);
  const handleRegisterExporter = useCallback((fn: CanvasBlobExporter | null) => {
    canvasExporterRef.current = fn;
  }, []);

  // ── 图库 / 相册 / 预设资产 ──
  const [albums, setAlbums] = useState<AlbumItem[]>(INITIAL_ALBUMS);
  const [photos, setPhotos] = useState<PhotoAsset[]>(INITIAL_PHOTOS);
  const [presets, setPresets] = useState<PresetGene[]>(INITIAL_PRESET_GENES);
  const [activeAlbumId, setActiveAlbumId] = useState<string | "all" | "trash">(DEMO_ALBUM_ID);
  const [activePhotoId, setActivePhotoId] = useState<string>(INITIAL_PHOTOS[0].id);
  const [minRatingFilter, setMinRatingFilter] = useState<number>(0);
  const [flagFilter, setFlagFilter] = useState<"all" | "pick" | "reject">("all");

  // ── 合成/本机纹理缓存（真实 RAW 绝不回退示例雪山！） ──
  const [customScenes, setCustomScenes] = useState<Record<string, GeneratedScene>>({});
  const thumbs = useMemo(() => {
    const map: Record<string, string> = {};
    for (const p of photos) {
      if (customScenes[p.id]) {
        map[p.id] = customScenes[p.id].dataUrl;
      } else if (p.customImageUrl) {
        map[p.id] = p.customImageUrl;
      } else if (!p.filePath) {
        // 仅内置演示合成图使用程序化场景；真实 RAW 无预览时留空展示暗房骨架加载态！
        map[p.id] = getOrCreateScene(p.sceneKind).dataUrl;
      }
    }
    return map;
  }, [photos, customScenes]);

  const activePhoto = useMemo(
    () => photos.find((p) => p.id === activePhotoId) ?? photos[0],
    [photos, activePhotoId],
  );

  // 真实 RAW 未解码完成时返回 null（展示暗房占位态），严禁回退 getOrCreateScene("alpine-sunrise")！
  const activeScene: GeneratedScene | null = useMemo(() => {
    if (customScenes[activePhoto.id]) {
      return customScenes[activePhoto.id];
    }
    if (activePhoto.filePath) {
      return null;
    }
    return getOrCreateScene(activePhoto.sceneKind);
  }, [activePhoto, customScenes]);

  const activeBranch = useMemo(
    () =>
      activePhoto.branches.find((b) => b.id === activePhoto.activeBranchId) ??
      activePhoto.branches[0],
    [activePhoto],
  );

  const activeBranchKey = `${activePhoto.id}::${activeBranch.id}`;
  const activePhotoIdRef = useRef(activePhoto.id);
  activePhotoIdRef.current = activePhoto.id;
  const activeBranchKeyRef = useRef(activeBranchKey);
  activeBranchKeyRef.current = activeBranchKey;
  const activeRecipeRef = useRef(activeBranch.recipe);
  activeRecipeRef.current = activeBranch.recipe;

  // 当前分支归属的光学实验室与 AiProgram（纳入撤销、保存 `.alba.json` 与全分辨率导出）
  const activeOpticalLab = useMemo(
    () => normalizeOpticalLab(activeBranch.opticalLab),
    [activeBranch.opticalLab],
  );
  const activeAiProgram = useMemo(
    () => activeBranch.aiProgram ?? {},
    [activeBranch.aiProgram],
  );

  // ── 按 (assetId, branchId) 独立隔离的全状态撤销/重做/落针/动态故事线/对话 ──
  const [undoStacksByBranch, setUndoStacksByBranch] = useState<Record<string, BranchHistorySnapshot[]>>({});
  const [redoStacksByBranch, setRedoStacksByBranch] = useState<Record<string, BranchHistorySnapshot[]>>({});
  const [storyStepsByBranch, setStoryStepsByBranch] = useState<Record<string, AiWhiteboxStep[]>>({});
  const [storyIndexByBranch, setStoryIndexByBranch] = useState<Record<string, number>>({});
  const [storyBaseByBranch, setStoryBaseByBranch] = useState<Record<string, DevelopRecipe>>({});
  const [storyBaseExtrasByBranch, setStoryBaseExtrasByBranch] = useState<
    Record<string, { opticalLab?: OpticalLabConfig; aiProgram?: AiProgramSpec }>
  >({});
  const [aiChatByAsset, setAiChatByAsset] = useState<Record<string, AiChatEntry[]>>({});

  const undoStack = undoStacksByBranch[activeBranchKey] ?? [];
  const redoStack = redoStacksByBranch[activeBranchKey] ?? [];
  const aiPins = pinsByBranch[activeBranchKey] ?? [];
  const aiSteps = storyStepsByBranch[activeBranchKey] ?? [];
  const storyboardIndex = clampStoryboardIndex(storyIndexByBranch[activeBranchKey], aiSteps.length);
  const aiChat = aiChatByAsset[activePhoto.id] ?? [];

  // 最新态 Ref 镜像（供原子撤销、AI 并发冲突检测、手机同步与 WAL 冲刷无闭包陈旧）
  const photosRef = useRef(photos);
  photosRef.current = photos;
  const customScenesRef = useRef(customScenes);
  customScenesRef.current = customScenes;
  const activePhotoRef = useRef(activePhoto);
  activePhotoRef.current = activePhoto;
  const activeBranchRef = useRef(activeBranch);
  activeBranchRef.current = activeBranch;
  const pinsByBranchRef = useRef(pinsByBranch);
  pinsByBranchRef.current = pinsByBranch;
  const storyStepsByBranchRef = useRef(storyStepsByBranch);
  storyStepsByBranchRef.current = storyStepsByBranch;
  const storyIndexByBranchRef = useRef(storyIndexByBranch);
  storyIndexByBranchRef.current = storyIndexByBranch;
  const storyBaseByBranchRef = useRef(storyBaseByBranch);
  storyBaseByBranchRef.current = storyBaseByBranch;
  const storyBaseExtrasByBranchRef = useRef(storyBaseExtrasByBranch);
  storyBaseExtrasByBranchRef.current = storyBaseExtrasByBranch;

  // 场景缓存写入：按 (assetId, precision) 保护高精度 RGBA16F 不被重扫嵌入 JPEG 覆盖，并对 F16 施加上限 LRU 淘汰
  const mergeCustomScenesWithLru = useCallback(
    (
      prev: Record<string, GeneratedScene>,
      incoming: Record<string, GeneratedScene>,
      opts?: { allowDowngrade?: boolean; dropIds?: string[] },
    ): Record<string, GeneratedScene> => {
      const next: Record<string, GeneratedScene> = { ...prev };
      if (opts?.dropIds) {
        for (const dropId of opts.dropIds) {
          delete next[dropId];
          f16LruOrderRef.current = f16LruOrderRef.current.filter((x) => x !== dropId);
          darkroomBaseLoadedRef.current.delete(dropId);
        }
      }
      for (const [assetId, scene] of Object.entries(incoming)) {
        const existing = next[assetId];
        if (!opts?.allowDowngrade && existing?.isLinearRec2020 && !scene.isLinearRec2020) {
          continue;
        }
        next[assetId] = scene;
        if (scene.isLinearRec2020) {
          f16LruOrderRef.current = [
            ...f16LruOrderRef.current.filter((x) => x !== assetId),
            assetId,
          ];
        } else if (opts?.allowDowngrade) {
          f16LruOrderRef.current = f16LruOrderRef.current.filter((x) => x !== assetId);
        }
      }
      while (f16LruOrderRef.current.length > MAX_LINEAR_F16_SCENES) {
        const curActiveId = activePhotoRef.current?.id;
        const evictIdx = f16LruOrderRef.current.findIndex((x) => x !== curActiveId);
        const idx = evictIdx >= 0 ? evictIdx : 0;
        const [evictId] = f16LruOrderRef.current.splice(idx, 1);
        if (evictId && next[evictId]?.isLinearRec2020) {
          const { linearRgba16f: _drop, ...rest } = next[evictId];
          next[evictId] = { ...rest, isLinearRec2020: false };
          darkroomBaseLoadedRef.current.delete(evictId);
        }
      }
      return next;
    },
    [],
  );

  const getBranchWalSeq = useCallback((photo: PhotoAsset, branchId: string) => {
    const wKey = makeWalEntryKey(photo.id, photo.filePath, branchId);
    if (!walSeqByBranchRef.current[wKey]) {
      walSeqByBranchRef.current[wKey] = { dirtySeq: 0, savedSeq: 0 };
    }
    return { wKey, seq: walSeqByBranchRef.current[wKey] };
  }, []);

  const bumpBranchDirtyAndRevision = useCallback(
    (photo: PhotoAsset, branchId: string) => {
      const bKey = `${photo.id}::${branchId}`;
      branchRevisionByKeyRef.current[bKey] = (branchRevisionByKeyRef.current[bKey] ?? 0) + 1;
      const { seq } = getBranchWalSeq(photo, branchId);
      seq.dirtySeq += 1;
      return seq.dirtySeq;
    },
    [getBranchWalSeq],
  );

  const captureBranchSnapshot = useCallback(
    (branchKey: string, branchObj?: RecipeBranch): BranchHistorySnapshot => {
      const br = branchObj ?? activeBranchRef.current;
      const steps = storyStepsByBranchRef.current[branchKey] ?? [];
      const idx = storyIndexByBranchRef.current[branchKey] ?? steps.length;
      const base = storyBaseByBranchRef.current[branchKey] ?? cloneDefaultRecipe();
      const pins = pinsByBranchRef.current[branchKey] ?? [];
      return {
        recipe: deepCloneRecipe(br.recipe),
        opticalLab: br.opticalLab ? normalizeOpticalLab(br.opticalLab) : undefined,
        aiProgram: br.aiProgram ? JSON.parse(JSON.stringify(br.aiProgram)) : undefined,
        pins: pins.map((p) => ({ ...p })),
        storyboardBaseline: deepCloneRecipe(base),
        storyboardSteps: steps.map((s) => ({
          ...s,
          baseSnapshot: s.baseSnapshot ? deepCloneRecipe(s.baseSnapshot) : undefined,
          snapshot: s.snapshot ? deepCloneRecipe(s.snapshot) : undefined,
          opticalLabSnapshot: s.opticalLabSnapshot ? normalizeOpticalLab(s.opticalLabSnapshot) : undefined,
        })),
        storyboardIndex: idx,
      };
    },
    [],
  );

  const setActivePins = useCallback(
    (updater: CanvasAiPin[] | ((prev: CanvasAiPin[]) => CanvasAiPin[])) => {
      const key = activeBranchKeyRef.current;
      const curPhoto = activePhotoRef.current;
      const curBranch = activeBranchRef.current;
      const beforeSnap = captureBranchSnapshot(key, curBranch);
      setUndoStacksByBranch((prev) => ({
        ...prev,
        [key]: [...(prev[key] ?? []).slice(-49), beforeSnap],
      }));
      setRedoStacksByBranch((prev) => ({ ...prev, [key]: [] }));
      bumpBranchDirtyAndRevision(curPhoto, curBranch.id);
      setPinsByBranch((prev) => {
        const cur = prev[key] ?? [];
        const next = typeof updater === "function" ? updater(cur) : updater;
        const merged = { ...prev, [key]: next };
        pinsByBranchRef.current = merged;
        return merged;
      });
    },
    [bumpBranchDirtyAndRevision, captureBranchSnapshot],
  );

  const appendChatEntry = useCallback((assetId: string, entries: AiChatEntry[]) => {
    setAiChatByAsset((prev) => ({
      ...prev,
      [assetId]: [...(prev[assetId] ?? []), ...entries],
    }));
  }, []);

  // ── 悬停预设/流派预览（严格限定作用域，离开视图/面板/分支即刻失效，绝不污染真实配方与导出） ──
  type TransientPreviewOrigin = "genemap-view" | "right-presets" | "instant-panel";
  const [previewDelta, setPreviewDelta] = useState<Partial<DevelopRecipe> | null>(null);
  const [previewFullRecipe, setPreviewFullRecipe] = useState<DevelopRecipe | null>(null);
  const [previewLabel, setPreviewLabel] = useState<string | null>(null);
  const [previewOrigin, setPreviewOrigin] = useState<TransientPreviewOrigin | null>(null);
  const [previewTargetKey, setPreviewTargetKey] = useState<string | null>(null);
  const previewOriginRef = useRef<TransientPreviewOrigin | null>(null);

  const currentBranchScopeKey = `${activePhoto.id}::${activeBranch.id}`;

  const setTransientPreview = useCallback(
    (
      origin: TransientPreviewOrigin,
      targetKey: string,
      opts: {
        delta?: Partial<DevelopRecipe> | null;
        fullRecipe?: DevelopRecipe | null;
        label?: string | null;
      },
    ) => {
      previewOriginRef.current = origin;
      setPreviewOrigin(origin);
      setPreviewTargetKey(targetKey);
      setPreviewDelta(opts.delta ?? null);
      setPreviewFullRecipe(opts.fullRecipe ?? null);
      setPreviewLabel(opts.label ?? null);
    },
    [],
  );

  const clearTransientPreview = useCallback((onlyOrigin?: TransientPreviewOrigin) => {
    if (onlyOrigin && previewOriginRef.current !== onlyOrigin) return;
    previewOriginRef.current = null;
    setPreviewOrigin(null);
    setPreviewTargetKey(null);
    setPreviewDelta(null);
    setPreviewFullRecipe(null);
    setPreviewLabel(null);
  }, []);

  const isTransientPreviewActive =
    previewTargetKey === currentBranchScopeKey &&
    ((previewOrigin === "genemap-view" && viewMode === "genemap") ||
      (previewOrigin === "right-presets" &&
        viewMode !== "genemap" &&
        rightDevelopOpen &&
        workspaceMode !== "instant" &&
        rightTab === "presets") ||
      (previewOrigin === "instant-panel" &&
        viewMode !== "genemap" &&
        rightDevelopOpen &&
        workspaceMode === "instant"));

  const activePreviewLabel = isTransientPreviewActive ? previewLabel : null;

  useEffect(() => {
    if (
      !isTransientPreviewActive &&
      (previewOrigin !== null ||
        previewDelta !== null ||
        previewFullRecipe !== null ||
        previewLabel !== null)
    ) {
      clearTransientPreview();
    }
  }, [
    clearTransientPreview,
    isTransientPreviewActive,
    previewDelta,
    previewFullRecipe,
    previewLabel,
    previewOrigin,
  ]);

  const effectiveRecipe = useMemo(() => {
    if (!isTransientPreviewActive) return activeBranch.recipe;
    if (previewFullRecipe) return previewFullRecipe;
    return mergeDelta(activeBranch.recipe, previewDelta);
  }, [activeBranch.recipe, isTransientPreviewActive, previewDelta, previewFullRecipe]);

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
  const [splitCurtainX, setSplitCurtainX] = useState(-1);
  const [telemetry, setTelemetry] = useState<CanvasTelemetry>(INITIAL_TELEMETRY);

  // ── 云端大模型暗房协作者状态（桌面启动真实队列为空，绝不放假任务） ──
  const [llmConfig, setLlmConfig] = useState<LlmCollaboratorConfig>(INITIAL_LLM_CONFIG);
  const [batchJobs, setBatchJobs] = useState<BatchQueueJob[]>([]);
  const [sandbox, setSandbox] = useState<TasteSandboxConfig>(INITIAL_TASTE_SANDBOX);
  const [toastMsg, setToastMsg] = useState<string | null>(null);

  const flashToast = useCallback((msg: string) => {
    setToastMsg(msg);
  }, []);

  useEffect(() => {
    if (!toastMsg) return;
    const t = setTimeout(() => setToastMsg(null), 2600);
    return () => clearTimeout(t);
  }, [toastMsg]);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    document.documentElement.classList.toggle("dark", theme === "night");
  }, [theme]);

  // 仅在非紧凑窗口下持久化左右边栏开合状态，避免小窗自动折叠覆盖用户的宽屏偏好
  useEffect(() => {
    if (isCompactWindow) return;
    writePersistedPanelLayout({ leftOpen, rightDevelopOpen, aiDrawerOpen });
  }, [leftOpen, rightDevelopOpen, aiDrawerOpen, isCompactWindow]);

  const openAiDrawer = useCallback(() => {
    setAiDrawerOpen(true);
    if (typeof window !== "undefined" && window.innerWidth <= 1280) {
      setLeftOpen(false);
      setRightDevelopOpen(false);
    }
  }, []);

  const toggleAiDrawer = useCallback(() => {
    if (aiDrawerOpen) {
      setAiDrawerOpen(false);
    } else {
      openAiDrawer();
    }
  }, [aiDrawerOpen, openAiDrawer]);

  // 小窗响应式布局（<= 1180px 时自动收起左右侧栏，保证主图 Canvas 宽度 >= 480px）
  useEffect(() => {
    const onResize = () => {
      const compact = window.innerWidth <= 1180;
      setIsCompactWindow(compact);
      if (compact) {
        setLeftOpen(false);
        setAiDrawerOpen(false);
      }
    };
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

  // 切图时自动清除旧图的烘焙预览直显层
  useEffect(() => {
    setBakedPreview((cur) => (cur && cur.photoId !== activePhoto.id ? null : cur));
  }, [activePhoto.id]);

  // ── WAL v3 冲刷器（按 `${assetKey}::${branchId}` 增量写回，绝不覆盖未装载真实路径条目！） ──
  const flushBranchWalNow = useCallback(
    (
      photo: PhotoAsset,
      branch: RecipeBranch,
      opts?: {
        forceWrite?: boolean;
        updateLastActive?: boolean;
        pruneCleanOnQuota?: boolean;
        allowCompactFallback?: boolean;
        invalidateStaleMaxSavedSeq?: number;
        overrideStoryboard?: {
          base?: DevelopRecipe;
          steps: AiWhiteboxStep[];
          index: number;
        };
      },
    ) => {
      const bKey = `${photo.id}::${branch.id}`;
      const pins = pinsByBranchRef.current[bKey] ?? [];
      const steps = opts?.overrideStoryboard
        ? opts.overrideStoryboard.steps
        : (storyStepsByBranchRef.current[bKey] ?? []);
      const idx = opts?.overrideStoryboard
        ? opts.overrideStoryboard.index
        : (storyIndexByBranchRef.current[bKey] ?? steps.length);
      const base = opts?.overrideStoryboard
        ? (opts.overrideStoryboard.base ?? storyBaseByBranchRef.current[bKey])
        : storyBaseByBranchRef.current[bKey];
      const baseExtras = storyBaseExtrasByBranchRef.current[bKey];
      const { seq } = getBranchWalSeq(photo, branch.id);
      const isDirty = seq.dirtySeq > seq.savedSeq;
      const modified = isBranchStateModified({
        recipe: branch.recipe,
        opticalLab: branch.opticalLab,
        aiProgram: branch.aiProgram,
        pins,
      });

      // 关键防覆盖门禁：
      // 1) 未修改且 dirtySeq===0 的初始演示图绝不写入 WAL，避免把未装载真实路径的 WAL 覆盖成 0 EV / 0/0！
      // 注意：若 dirtySeq > 0（例如磁盘 +2 EV 未保存归零到 0 EV），即使当前相对默认值未修改也必须写回 WAL！
      if (!opts?.forceWrite && seq.dirtySeq === 0 && !modified) {
        return;
      }

      // 2) 若 pendingWalStoreRef 中尚有未装载的真实路径脏条目，演示图绝不抢占 lastActive 指针！
      const pendingStore = pendingWalStoreRef.current;
      const hasPendingRealDirty = Boolean(
        pendingStore &&
          Object.values(pendingStore.entries).some(
            (e) => Boolean(e.filePath) && e.dirtySeq > e.savedSeq,
          ),
      );
      const allowUpdateLastActive =
        opts?.updateLastActive !== undefined
          ? opts.updateLastActive
          : Boolean(photo.filePath) || !hasPendingRealDirty;

      const clock = nowClock();
      const clampedIdx = clampStoryboardIndex(idx, steps.length);
      const walEntry: WalBranchEntry = {
        assetId: photo.id,
        filePath: photo.filePath ?? null,
        photoFilename: photo.filename,
        branchId: branch.id,
        parentId: branch.parentId ?? null,
        branchLabel: branch.label,
        recipe: deepCloneRecipe(branch.recipe),
        opticalLab: hasActiveOpticalLab(branch.opticalLab)
          ? normalizeOpticalLab(branch.opticalLab)
          : undefined,
        aiProgram: branch.aiProgram && Object.keys(branch.aiProgram).length > 0 ? branch.aiProgram : undefined,
        baselineOpticalLab: baseExtras?.opticalLab,
        baselineAiProgram: baseExtras?.aiProgram,
        pins: pins.map((p) => ({ ...p })),
        storyboardBaseline: base ? deepCloneRecipe(base) : undefined,
        storyboardSteps: steps.length > 0 ? steps : isDirty ? [] : undefined,
        storyboardIndex: steps.length > 0 ? clampedIdx : 0,
        dirtySeq: seq.dirtySeq,
        savedSeq: seq.savedSeq,
        updatedAt: clock,
      };
      // R5-02：同步写入内存级分支 WAL 缓存，不受 localStorage QuotaExceededError 影响；保存完成后同步更新为干净状态
      const prevMem = inMemoryDirtyBranchesRef.current.get(bKey);
      const isNewerOrEqualMem =
        !prevMem ||
        walEntry.dirtySeq > prevMem.dirtySeq ||
        (walEntry.dirtySeq === prevMem.dirtySeq &&
          (walEntry.savedSeq > prevMem.savedSeq ||
            (walEntry.savedSeq === prevMem.savedSeq &&
              (walEntry.updatedAt || "").localeCompare(prevMem.updatedAt || "") >= 0)));
      if (isNewerOrEqualMem) {
        inMemoryDirtyBranchesRef.current.set(bKey, walEntry);
      }

      const ok = upsertSessionWalEntry(walEntry, {
        updateLastActive: allowUpdateLastActive,
        pruneCleanOnQuota: opts?.pruneCleanOnQuota,
        allowCompactFallback: opts?.allowCompactFallback,
        invalidateStaleMaxSavedSeq: opts?.invalidateStaleMaxSavedSeq,
      });
      if (allowUpdateLastActive) {
        inMemoryLastActiveRef.current = ok
          ? null
          : {
              assetId: photo.id,
              filePath: photo.filePath ?? null,
              branchId: branch.id,
            };
      }
      if (ok) {
        setWalStatus("ready");
        setWalSavedAt(clock);
      } else {
        setWalStatus("unavailable");
      }
    },
    [getBranchWalSeq],
  );

  // 将已扫描/打开的真实资产与 WAL v3 中待恢复条目对齐（恢复 recipe/opticalLab/aiProgram/pins/storyboard/seq）
  const rehydrateAssetsWithWal = useCallback(
    (incomingAssets: PhotoAsset[]): {
      assets: PhotoAsset[];
      preferredAssetId: string | null;
      restoredCount: number;
      restoredSummary: string | null;
      restoredPins: Record<string, CanvasAiPin[]>;
      restoredSteps: Record<string, AiWhiteboxStep[]>;
      restoredBaselines: Record<string, DevelopRecipe>;
      restoredIndices: Record<string, number>;
      restoredBaseExtras: Record<string, { opticalLab?: OpticalLabConfig; aiProgram?: AiProgramSpec }>;
    } => {
      const diskStore = readSessionWalV3() ?? pendingWalStoreRef.current;
      const restoredPins: Record<string, CanvasAiPin[]> = {};
      const restoredSteps: Record<string, AiWhiteboxStep[]> = {};
      const restoredBaselines: Record<string, DevelopRecipe> = {};
      const restoredIndices: Record<string, number> = {};
      const restoredBaseExtras: Record<string, { opticalLab?: OpticalLabConfig; aiProgram?: AiProgramSpec }> = {};
      let restoredCount = 0;
      let restoredSummary: string | null = null;
      let preferredAssetId: string | null = null;

      if (!diskStore && inMemoryDirtyBranchesRef.current.size === 0) {
        return {
          assets: incomingAssets,
          preferredAssetId,
          restoredCount,
          restoredSummary,
          restoredPins,
          restoredSteps,
          restoredBaselines,
          restoredIndices,
          restoredBaseExtras,
        };
      }

      // R5-02：合并 localStorage WAL 与内存级脏分支缓存（按不可变 assetId + branchId 取较新条目）
      const mergedEntries: Record<string, WalBranchEntry> = {
        ...(diskStore?.entries ?? {}),
      };
      for (const memEntry of inMemoryDirtyBranchesRef.current.values()) {
        const wKey = makeWalEntryKey(memEntry.assetId, memEntry.filePath, memEntry.branchId);
        let matchKey = wKey;
        let existing = mergedEntries[wKey];
        const normMemId = memEntry.assetId.trim();
        if (!existing && normMemId && normMemId !== "unknown") {
          for (const [k, v] of Object.entries(mergedEntries)) {
            if (v.assetId.trim() === normMemId && v.branchId === memEntry.branchId) {
              matchKey = k;
              existing = v;
              break;
            }
          }
        }
        const memIsFresher =
          !existing ||
          memEntry.dirtySeq > existing.dirtySeq ||
          (memEntry.dirtySeq === existing.dirtySeq &&
            (memEntry.savedSeq > existing.savedSeq ||
              (memEntry.savedSeq === existing.savedSeq &&
                (memEntry.updatedAt || "").localeCompare(existing.updatedAt || "") >= 0)));
        if (memIsFresher) {
          if (matchKey !== wKey) {
            delete mergedEntries[matchKey];
          }
          mergedEntries[wKey] = memEntry;
        }
      }
      const memLastActive = inMemoryLastActiveRef.current;
      const store: SessionWalStoreV3 = {
        schema: "alba-wal/v3",
        lastActiveAssetId: memLastActive ? memLastActive.assetId : (diskStore?.lastActiveAssetId ?? null),
        lastActiveFilePath: memLastActive ? memLastActive.filePath : (diskStore?.lastActiveFilePath ?? null),
        lastActiveBranchId: memLastActive ? memLastActive.branchId : (diskStore?.lastActiveBranchId ?? null),
        entries: mergedEntries,
        updatedAt: diskStore?.updatedAt ?? "",
      };

      const normLastPath = normalizeAssetPathKey(store.lastActiveFilePath);

      const assets = incomingAssets.map((asset) => {
        const matches = findMatchingWalEntries(store, asset.id, asset.filePath);
        if (matches.length === 0) return asset;

        let nextAsset = { ...asset, branches: asset.branches.map((b) => ({ ...b })) };
        const dirtyEntries: WalBranchEntry[] = [];
        for (const entry of matches) {
          // R3-01：严格以 dirtySeq > savedSeq 判定是否恢复，绝不用「相对默认配方是否非零」跳过（确保磁盘 +2 归零至 0 后正确恢复为 0）
          if (entry.dirtySeq <= entry.savedSeq) {
            continue;
          }

          const targetRecipe = normalizeRecipe(entry.recipe);
          const targetOptical = entry.opticalLab ? normalizeOpticalLab(entry.opticalLab) : undefined;
          const targetAiProgram = entry.aiProgram;
          const isCompactTruncated = entry.compactTruncatedSteps === true;
          const hasFullWalSteps = entry.storyboardSteps !== undefined && !isCompactTruncated;
          const preferredTailStep =
            isCompactTruncated && entry.storyboardSteps && entry.storyboardSteps.length > 0
              ? entry.storyboardSteps[entry.storyboardSteps.length - 1]
              : undefined;

          const matchedBranchIdx = nextAsset.branches.findIndex((b) => b.id === entry.branchId);
          let targetBranchId: string;
          let resolvedSteps: AiWhiteboxStep[];
          let resolvedIndex: number;
          let resolvedBaseline: DevelopRecipe;
          let resolvedBaseExtras: { opticalLab?: OpticalLabConfig; aiProgram?: AiProgramSpec };
          let shouldEmitSteps: boolean;
          if (matchedBranchIdx >= 0) {
            const diskBranch = nextAsset.branches[matchedBranchIdx];
            targetBranchId = diskBranch.id;
            const diskSteps = diskBranch.storyboardSteps ?? [];
            const baseSteps = hasFullWalSteps ? (entry.storyboardSteps ?? []) : diskSteps;
            const baseRecipe = hasFullWalSteps
              ? entry.storyboardBaseline ??
                (baseSteps.length > 0 && baseSteps[0].baseSnapshot
                  ? normalizeRecipe(baseSteps[0].baseSnapshot)
                  : diskBranch.storyboardBaseline ?? normalizeRecipe(diskBranch.recipe))
              : baseSteps.length > 0
                ? diskBranch.storyboardBaseline ??
                  (baseSteps[0].baseSnapshot
                    ? normalizeRecipe(baseSteps[0].baseSnapshot)
                    : normalizeRecipe(diskBranch.recipe))
                : normalizeRecipe(diskBranch.recipe);
            resolvedBaseExtras = {
              opticalLab:
                entry.baselineOpticalLab ??
                diskBranch.baselineOpticalLab ??
                (!hasFullWalSteps && baseSteps.length === 0 ? diskBranch.opticalLab : undefined),
              aiProgram:
                entry.baselineAiProgram ??
                diskBranch.baselineAiProgram ??
                (!hasFullWalSteps && baseSteps.length === 0 ? diskBranch.aiProgram : undefined),
            };
            const reconciled = reconcileStoryboardTail(
              baseSteps,
              baseRecipe,
              resolvedBaseExtras,
              targetRecipe,
              targetOptical,
              targetAiProgram,
              hasFullWalSteps ? entry.storyboardIndex : baseSteps.length,
              {
                forceReconcileWhenEmpty: !hasFullWalSteps,
                preferredStepMeta: preferredTailStep,
                labelPrefix: "恢复未保存编辑 · ",
                timestamp: entry.updatedAt || nowClock(),
              },
            );
            resolvedSteps = reconciled.steps;
            resolvedIndex = reconciled.index;
            resolvedBaseline = reconciled.baseline;
            shouldEmitSteps = hasFullWalSteps || resolvedSteps.length > 0 || reconciled.appended;
            nextAsset.branches = nextAsset.branches.map((b) =>
              b.id === targetBranchId
                ? {
                    ...b,
                    recipe: targetRecipe,
                    opticalLab: targetOptical,
                    aiProgram: targetAiProgram,
                    baselineOpticalLab: resolvedBaseExtras.opticalLab,
                    baselineAiProgram: resolvedBaseExtras.aiProgram,
                    storyboardBaseline: resolvedBaseline,
                    storyboardSteps: shouldEmitSteps ? resolvedSteps : b.storyboardSteps,
                    storyboardIndex: resolvedIndex,
                  }
                : b,
            );
          } else {
            // R3-01：未落盘新分支在磁盘分支列表中不存在时，按原 branchId / parentId / label 独立重建，严禁覆写已有磁盘分支！
            targetBranchId = entry.branchId;
            const baseSteps = hasFullWalSteps ? (entry.storyboardSteps ?? []) : [];
            const baseRecipe = hasFullWalSteps
              ? entry.storyboardBaseline ??
                (baseSteps.length > 0 && baseSteps[0].baseSnapshot
                  ? normalizeRecipe(baseSteps[0].baseSnapshot)
                  : cloneDefaultRecipe())
              : entry.storyboardBaseline ?? deepCloneRecipe(targetRecipe);
            resolvedBaseExtras = {
              opticalLab: entry.baselineOpticalLab,
              aiProgram: entry.baselineAiProgram,
            };
            const reconciled = reconcileStoryboardTail(
              baseSteps,
              baseRecipe,
              resolvedBaseExtras,
              targetRecipe,
              targetOptical,
              targetAiProgram,
              hasFullWalSteps ? entry.storyboardIndex : 0,
              {
                forceReconcileWhenEmpty: !hasFullWalSteps,
                preferredStepMeta: preferredTailStep,
                labelPrefix: "恢复未保存编辑 · ",
                timestamp: entry.updatedAt || nowClock(),
              },
            );
            resolvedSteps = reconciled.steps;
            resolvedIndex = reconciled.index;
            resolvedBaseline = reconciled.baseline;
            shouldEmitSteps = hasFullWalSteps || resolvedSteps.length > 0 || reconciled.appended;
            const recoveredBranch: RecipeBranch = {
              id: entry.branchId,
              parentId: entry.parentId ?? nextAsset.activeBranchId ?? null,
              label: entry.branchLabel || "已恢复版本",
              author: "human",
              createdAt: entry.updatedAt || nowClock(),
              recipe: targetRecipe,
              opticalLab: targetOptical,
              aiProgram: targetAiProgram,
              baselineOpticalLab: resolvedBaseExtras.opticalLab,
              baselineAiProgram: resolvedBaseExtras.aiProgram,
              storyboardBaseline: resolvedBaseline,
              storyboardSteps: shouldEmitSteps ? resolvedSteps : undefined,
              storyboardIndex: resolvedIndex,
            };
            nextAsset.branches = [...nextAsset.branches, recoveredBranch];
          }
          dirtyEntries.push(entry);

          const bKey = `${nextAsset.id}::${targetBranchId}`;
          const wKey = makeWalEntryKey(nextAsset.id, nextAsset.filePath, targetBranchId);
          const existingSeq = walSeqByBranchRef.current[wKey];
          if (!existingSeq) {
            walSeqByBranchRef.current[wKey] = {
              dirtySeq: entry.dirtySeq,
              savedSeq: entry.savedSeq,
            };
          } else {
            // R5-01：原地更新活序号对象，避免挂起的异步保存回调改到被替换的旧对象
            existingSeq.dirtySeq = Math.max(existingSeq.dirtySeq, entry.dirtySeq);
            existingSeq.savedSeq = Math.max(existingSeq.savedSeq, entry.savedSeq);
          }
          if (entry.pins) restoredPins[bKey] = entry.pins;
          if (shouldEmitSteps) {
            restoredSteps[bKey] = resolvedSteps;
            restoredIndices[bKey] = resolvedIndex;
            if (resolvedSteps.length > 0) {
              restoredBaselines[bKey] = resolvedBaseline;
            }
          } else {
            restoredIndices[bKey] = 0;
          }
          if (resolvedBaseExtras.opticalLab || resolvedBaseExtras.aiProgram) {
            restoredBaseExtras[bKey] = resolvedBaseExtras;
          }

          restoredCount++;
          if (!restoredSummary) {
            restoredSummary = `${entry.photoFilename}（修订 ${entry.dirtySeq}/${entry.savedSeq}）`;
          }
        }

        // R4-04：先完整合并该照片下所有脏 WAL 分支，再统一按 lastActiveBranchId 选定唯一活动支
        if (dirtyEntries.length > 0) {
          const assetNormPath = normalizeAssetPathKey(nextAsset.filePath);
          const hasLastAssetId = Boolean(store.lastActiveAssetId && store.lastActiveAssetId.trim().length > 0);
          const isLastActiveAsset = hasLastAssetId
            ? nextAsset.id === store.lastActiveAssetId!.trim()
            : Boolean(normLastPath && assetNormPath === normLastPath);
          if (isLastActiveAsset) {
            preferredAssetId = nextAsset.id;
          }
          const canUseLastBranch = Boolean(
            store.lastActiveBranchId &&
              (isLastActiveAsset || (!hasLastAssetId && !normLastPath)) &&
              nextAsset.branches.some((b) => b.id === store.lastActiveBranchId),
          );
          if (canUseLastBranch && store.lastActiveBranchId) {
            nextAsset.activeBranchId = store.lastActiveBranchId;
          } else {
            const latestDirty = [...dirtyEntries].sort((a, b) => {
              const tCmp = (b.updatedAt || "").localeCompare(a.updatedAt || "");
              if (tCmp !== 0) return tCmp;
              return b.dirtySeq - a.dirtySeq;
            })[0];
            nextAsset.activeBranchId = latestDirty.branchId;
          }
        }
        return nextAsset;
      });

      if (restoredCount > 0 && pendingWalStoreRef.current) {
        // 仅清除已成功装载并恢复的条目引用（有 assetId 时按 assetId 匹配，避免误删同路径不同 ID 的其他条目）
        const loadedPaths = new Set(
          assets.map((a) => normalizeAssetPathKey(a.filePath)).filter(Boolean),
        );
        const loadedIds = new Set(assets.map((a) => a.id));
        const remaining: Record<string, (typeof store.entries)[string]> = {};
        for (const [k, v] of Object.entries(pendingWalStoreRef.current.entries)) {
          const hit = v.assetId
            ? loadedIds.has(v.assetId)
            : Boolean(v.filePath && loadedPaths.has(normalizeAssetPathKey(v.filePath)));
          if (!hit) remaining[k] = v;
        }
        pendingWalStoreRef.current = { ...pendingWalStoreRef.current, entries: remaining };
      }

      return {
        assets,
        preferredAssetId,
        restoredCount,
        restoredSummary,
        restoredPins,
        restoredSteps,
        restoredBaselines,
        restoredIndices,
        restoredBaseExtras,
      };
    },
    [],
  );

  // R5-01：发起扫描/打开路径瞬间，快照当前所有已载入资产各分支的 (dirtySeq, savedSeq)
  const captureScanStartVersions = useCallback(() => {
    const versions = new Map<string, { dirtySeq: number; savedSeq: number }>();
    const loadedAssetIds = new Set<string>();
    for (const photo of photosRef.current) {
      loadedAssetIds.add(photo.id);
      for (const branch of photo.branches) {
        const bKey = `${photo.id}::${branch.id}`;
        const wKey = makeWalEntryKey(photo.id, photo.filePath, branch.id);
        const seq = walSeqByBranchRef.current[wKey];
        versions.set(bKey, {
          dirtySeq: seq?.dirtySeq ?? 0,
          savedSeq: seq?.savedSeq ?? 0,
        });
      }
    }
    return { versions, loadedAssetIds };
  }, []);

  // R5-01：慢扫描回包到达时，若某同 assetId + branchId 分支在扫描期间发生过本地编辑或保存，强制保留最新内存分支与附属状态
  const preserveLiveBranchesDuringScan = useCallback(
    (
      rehydratedAssets: PhotoAsset[],
      scanStart: {
        versions: Map<string, { dirtySeq: number; savedSeq: number }>;
        loadedAssetIds: Set<string>;
      },
      initialPreferredAssetId: string | null,
      maps: {
        restoredStepsAll: Record<string, AiWhiteboxStep[]>;
        restoredBaselinesAll: Record<string, DevelopRecipe>;
        restoredIndicesAll: Record<string, number>;
        restoredBaseExtrasAll: Record<string, { opticalLab?: OpticalLabConfig; aiProgram?: AiProgramSpec }>;
        restoredPins: Record<string, CanvasAiPin[]>;
      },
    ): { assets: PhotoAsset[]; preferredAssetId: string | null } => {
      let preferredAssetId = initialPreferredAssetId;
      const assets = rehydratedAssets.map((asset) => {
        if (!scanStart.loadedAssetIds.has(asset.id)) {
          let revAdjusted = false;
          const syncedBranches = asset.branches.map((branch) => {
            const bKey = `${asset.id}::${branch.id}`;
            const prevConfirmed = diskRevisionByBranchRef.current[bKey] ?? 0;
            const incomingRev = branch.diskBranchRevision ?? 0;
            const mergedRev = Math.max(prevConfirmed, incomingRev);
            if (mergedRev > prevConfirmed) {
              diskRevisionByBranchRef.current[bKey] = mergedRev;
            }
            if (mergedRev !== incomingRev) {
              revAdjusted = true;
              return { ...branch, diskBranchRevision: mergedRev };
            }
            return branch;
          });
          return revAdjusted ? { ...asset, branches: syncedBranches } : asset;
        }
        const livePhoto = photosRef.current.find((p) => p.id === asset.id);
        if (!livePhoto) return asset;

        let preservedAny = false;
        let revAdjusted = false;
        const nextBranches = asset.branches.map((branch) => {
          const bKey = `${asset.id}::${branch.id}`;
          const startSeq = scanStart.versions.get(bKey);
          const wKey = makeWalEntryKey(livePhoto.id, livePhoto.filePath, branch.id);
          const liveSeq = walSeqByBranchRef.current[wKey];
          const liveBranch = livePhoto.branches.find((b) => b.id === branch.id);
          const prevConfirmed = diskRevisionByBranchRef.current[bKey] ?? 0;
          const liveRev = liveBranch?.diskBranchRevision ?? 0;
          const incomingRev = branch.diskBranchRevision ?? 0;
          const mergedDiskRev = Math.max(prevConfirmed, liveRev, incomingRev);
          if (mergedDiskRev > prevConfirmed) {
            diskRevisionByBranchRef.current[bKey] = mergedDiskRev;
          }
          if (
            liveBranch &&
            startSeq &&
            liveSeq &&
            (liveSeq.dirtySeq > startSeq.dirtySeq || liveSeq.savedSeq > startSeq.savedSeq)
          ) {
            preservedAny = true;
            delete maps.restoredStepsAll[bKey];
            delete maps.restoredIndicesAll[bKey];
            delete maps.restoredBaselinesAll[bKey];
            delete maps.restoredBaseExtrasAll[bKey];
            delete maps.restoredPins[bKey];
            return { ...liveBranch, diskBranchRevision: mergedDiskRev };
          }
          if (mergedDiskRev !== incomingRev) {
            revAdjusted = true;
            return { ...branch, diskBranchRevision: mergedDiskRev };
          }
          return branch;
        });

        // 保留扫描期间本地新建（且可能已完成保存）的分支
        for (const liveBranch of livePhoto.branches) {
          const bKey = `${asset.id}::${liveBranch.id}`;
          if (
            !scanStart.versions.has(bKey) &&
            !nextBranches.some((b) => b.id === liveBranch.id)
          ) {
            preservedAny = true;
            delete maps.restoredStepsAll[bKey];
            delete maps.restoredIndicesAll[bKey];
            delete maps.restoredBaselinesAll[bKey];
            delete maps.restoredBaseExtrasAll[bKey];
            delete maps.restoredPins[bKey];
            const mergedDiskRev = Math.max(
              diskRevisionByBranchRef.current[bKey] ?? 0,
              liveBranch.diskBranchRevision ?? 0,
            );
            diskRevisionByBranchRef.current[bKey] = mergedDiskRev;
            nextBranches.push({ ...liveBranch, diskBranchRevision: mergedDiskRev });
          }
        }

        if (!preservedAny && !revAdjusted) return asset;
        if (preservedAny && asset.id === activePhotoIdRef.current) {
          preferredAssetId = asset.id;
        }
        const nextActiveBranchId =
          preservedAny && nextBranches.some((b) => b.id === livePhoto.activeBranchId)
            ? livePhoto.activeBranchId
            : asset.activeBranchId;
        return {
          ...asset,
          branches: nextBranches,
          activeBranchId: nextActiveBranchId,
        };
      });
      return { assets, preferredAssetId };
    },
    [],
  );

  // ── WAL v3 启动恢复：先读盘保留所有未装载真片条目，仅对已装载条目恢复，绝不抹除真实编辑 ──
  useEffect(() => {
    if (walInitRef.current) return;
    walInitRef.current = true;
    const store = readSessionWalV3();
    if (store) {
      pendingWalStoreRef.current = store;
      const currentPhotos = photosRef.current;
      const {
        assets,
        preferredAssetId,
        restoredCount,
        restoredSummary,
        restoredPins,
        restoredSteps,
        restoredBaselines,
        restoredIndices,
        restoredBaseExtras,
      } = rehydrateAssetsWithWal(currentPhotos);
      if (restoredCount > 0) {
        setPhotos(assets);
        if (preferredAssetId) setActivePhotoId(preferredAssetId);
        if (Object.keys(restoredPins).length > 0) {
          setPinsByBranch((prev) => ({ ...prev, ...restoredPins }));
        }
        if (Object.keys(restoredSteps).length > 0) {
          setStoryStepsByBranch((prev) => ({ ...prev, ...restoredSteps }));
        }
        if (Object.keys(restoredBaselines).length > 0) {
          setStoryBaseByBranch((prev) => ({ ...prev, ...restoredBaselines }));
        }
        if (Object.keys(restoredIndices).length > 0) {
          const stepsSnapshot = { ...storyStepsByBranchRef.current, ...restoredSteps };
          setStoryIndexByBranch((prev) => {
            const next = { ...prev };
            for (const [k, idx] of Object.entries(restoredIndices)) {
              next[k] = clampStoryboardIndex(idx, stepsSnapshot[k]?.length ?? 0);
            }
            return next;
          });
        }
        if (Object.keys(restoredBaseExtras).length > 0) {
          setStoryBaseExtrasByBranch((prev) => ({ ...prev, ...restoredBaseExtras }));
        }
        setWalSavedAt(store.updatedAt || nowClock());
        flashToast(`已恢复未保存编辑：${restoredSummary}`);
      }
    }
    setWalRestored(true);
  }, [flashToast, rehydrateAssetsWithWal]);

  // 实时防抖写入会话 WAL v3（覆盖 recipe + opticalLab + aiProgram + pins + storyboard；绝不覆盖未装载真实路径条目）
  useEffect(() => {
    if (!walRestored) return;
    if (walFlushTimerRef.current !== null) {
      window.clearTimeout(walFlushTimerRef.current);
    }
    const t = window.setTimeout(() => {
      walFlushTimerRef.current = null;
      flushBranchWalNow(activePhotoRef.current, activeBranchRef.current, {
        allowCompactFallback: true,
        pruneCleanOnQuota: true,
      });
    }, 650);
    walFlushTimerRef.current = t;
    return () => {
      window.clearTimeout(t);
      if (walFlushTimerRef.current === t) {
        walFlushTimerRef.current = null;
      }
    };
  }, [
    walRestored,
    flushBranchWalNow,
    activeBranch.aiProgram,
    activeBranch.id,
    activeBranch.label,
    activeBranch.opticalLab,
    activeBranch.recipe,
    activePhoto.filePath,
    activePhoto.filename,
    activePhoto.id,
    aiPins,
    aiSteps,
    storyboardIndex,
  ]);

  // 页面刷新或窗口关闭前同步落盘当前未防抖的脏编辑，杜绝快速重载丢失编辑
  useEffect(() => {
    if (!walRestored) return;
    const onBeforeUnload = () => {
      if (walFlushTimerRef.current !== null) {
        window.clearTimeout(walFlushTimerRef.current);
        walFlushTimerRef.current = null;
      }
      flushBranchWalNow(activePhotoRef.current, activeBranchRef.current, {
        forceWrite: true,
        allowCompactFallback: true,
        pruneCleanOnQuota: true,
      });
    };
    window.addEventListener("beforeunload", onBeforeUnload);
    return () => window.removeEventListener("beforeunload", onBeforeUnload);
  }, [walRestored, flushBranchWalNow]);

  // ── 重构 50+ 张真片缩略图懒加载：每资产独立状态机，绝不因前项完成而取消在途请求泄漏占位！ ──
  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
    };
  }, []);

  const pumpPreviewQueue = useCallback(() => {
    if (!albaBridge.isDesktop() || !isMountedRef.current) return;
    const MAX_CONCURRENCY = 3;
    while (previewInFlightCountRef.current < MAX_CONCURRENCY) {
      const list = photosRef.current;
      const curActiveId = activePhotoRef.current.id;
      const candidates = list.filter((p) => {
        if (p.trashedAt || !p.filePath) return false;
        if (customScenesRef.current[p.id]) return false;
        const st = previewStatusRef.current.get(p.id);
        return st === undefined;
      });
      if (candidates.length === 0) break;

      const target = candidates.find((p) => p.id === curActiveId) ?? candidates[0];
      if (!target || !target.filePath) break;

      previewStatusRef.current.set(target.id, "loading");
      previewInFlightCountRef.current += 1;

      const photoId = target.id;
      const filePath = target.filePath;

      void albaBridge
        .loadAssetPreview(filePath, 640)
        .then(async (res) => {
          if (!isMountedRef.current) return;
          if (res.ok && res.data.data_url) {
            try {
              const sc = await loadImageUrlAsScene(res.data.data_url);
              if (isMountedRef.current) {
                previewStatusRef.current.set(photoId, "done");
                setPreviewFailedIds((prev) => {
                  if (!prev[photoId]) return prev;
                  const next = { ...prev };
                  delete next[photoId];
                  return next;
                });
                setCustomScenes((prev) =>
                  prev[photoId] ? prev : mergeCustomScenesWithLru(prev, { [photoId]: sc }),
                );
                return;
              }
            } catch {
              // 解码失败进入 error 态以释放占位并支持重试
            }
          }
          previewStatusRef.current.set(photoId, "error");
          if (isMountedRef.current) {
            setPreviewFailedIds((prev) => ({ ...prev, [photoId]: true }));
          }
        })
        .catch(() => {
          previewStatusRef.current.set(photoId, "error");
          if (isMountedRef.current) {
            setPreviewFailedIds((prev) => ({ ...prev, [photoId]: true }));
          }
        })
        .finally(() => {
          previewInFlightCountRef.current = Math.max(0, previewInFlightCountRef.current - 1);
          if (isMountedRef.current) {
            pumpPreviewQueue();
          }
        });
    }
  }, []);

  useEffect(() => {
    pumpPreviewQueue();
  }, [photos, activePhoto.id, pumpPreviewQueue]);

  const retryLoadAssetScene = useCallback(
    (photoId: string, filePath?: string) => {
      previewStatusRef.current.delete(photoId);
      darkroomBaseLoadedRef.current.delete(photoId);
      setPreviewFailedIds((prev) => {
        const next = { ...prev };
        delete next[photoId];
        return next;
      });
      pumpPreviewQueue();
      if (albaBridge.isDesktop() && filePath) {
        setDarkroomBaseLoading(true);
        void albaBridge
          .loadDarkroomBase(filePath, 2048)
          .then(async (res) => {
            if (!isMountedRef.current) return;
            if (res.ok) {
              const baseScene = await loadDarkroomBaseAsScene(res.data);
              if (baseScene && isMountedRef.current) {
                darkroomBaseLoadedRef.current.set(
                  photoId,
                  baseScene.isLinearRec2020 ? "linear16f" : "sdr",
                );
                previewStatusRef.current.set(photoId, "done");
                setCustomScenes((prev) => mergeCustomScenesWithLru(prev, { [photoId]: baseScene }));
                setDarkroomBaseDcpMap((prev) => ({
                  ...prev,
                  [photoId]: baseScene.isLinearRec2020
                    ? `${res.data.dcp_profile ?? "原片色彩"} · 高精度原片`
                    : (res.data.dcp_profile ?? "原片色彩"),
                }));
              }
            }
          })
          .finally(() => {
            if (isMountedRef.current) setDarkroomBaseLoading(false);
          });
      }
    },
    [pumpPreviewQueue],
  );

  // ── 暗房所见即所得：选中真实 RAW 进入暗房时自动异步加载干净未调色的 2048px 线性 RAW 底图（优先 RGBA16F Rec.2020） ──
  useEffect(() => {
    if (!albaBridge.isDesktop()) return;
    if (viewMode === "gallery") return;
    const filePath = activePhoto.filePath;
    const photoId = activePhoto.id;
    if (!filePath) {
      setDarkroomBaseLoading(false);
      return;
    }
    const loadedPrecision = darkroomBaseLoadedRef.current.get(photoId);
    const existingScene = customScenesRef.current[photoId];
    if (
      loadedPrecision === "linear16f" &&
      existingScene?.isLinearRec2020 &&
      existingScene.linearRgba16f
    ) {
      // 刷新 F16 LRU 活跃度
      f16LruOrderRef.current = [
        ...f16LruOrderRef.current.filter((x) => x !== photoId),
        photoId,
      ];
      setDarkroomBaseLoading(false);
      return;
    }
    if (loadedPrecision === "sdr" && existingScene) {
      setDarkroomBaseLoading(false);
      return;
    }

    let cancelled = false;
    setDarkroomBaseLoading(true);
    void albaBridge.loadDarkroomBase(filePath, 2048).then(async (res) => {
      if (cancelled) return;
      if (res.ok) {
        try {
          const baseScene = await loadDarkroomBaseAsScene(res.data);
          if (!cancelled && baseScene) {
            darkroomBaseLoadedRef.current.set(
              photoId,
              baseScene.isLinearRec2020 ? "linear16f" : "sdr",
            );
            previewStatusRef.current.set(photoId, "done");
            setCustomScenes((prev) => mergeCustomScenesWithLru(prev, { [photoId]: baseScene }));
            setDarkroomBaseDcpMap((prev) => ({
              ...prev,
              [photoId]: baseScene.isLinearRec2020
                ? `${res.data.dcp_profile ?? "原片色彩"} · 高精度原片`
                : (res.data.dcp_profile ?? "原片色彩"),
            }));
          }
        } catch {
          // 保留现有内嵌预览
        }
      }
      if (!cancelled) setDarkroomBaseLoading(false);
    });
    return () => {
      cancelled = true;
    };
  }, [activePhoto.filePath, activePhoto.id, viewMode]);

  // ── 实时软打样分析（携带 recipe + opticalLab + aiProgram；切图/切分支/失败立刻清旧值！） ──
  const softProofAnalysis = useMemo(() => {
    if (!activeScene) {
      return {
        space: softProofSpace,
        label: softProofSpace === "off" ? "关闭" : softProofSpace,
        outOfGamutPct: 0,
        peakChroma: 0,
        cssFilter: "none",
        paperTintOverlay: null,
      };
    }
    return analyzeSoftProofGamut(activeScene, effectiveRecipe, softProofSpace);
  }, [activeScene, effectiveRecipe, softProofSpace]);

  useEffect(() => {
    // P1-11：任何 early return 前先递增代次，彻底拦截迟到软打样回包回填！
    const rev = ++softProofRevRef.current;
    // 切换照片、分支、色彩空间或参数变化时立即清空旧超色域数值与警示叠图，绝不沿用旧图/失败旧数据！
    setDesktopSoftProofOog(null);
    setDesktopSoftProofWarningUrl(null);
    if (softProofSpace === "off") return;
    if (!albaBridge.isDesktop() || !activePhoto.filePath) return;

    const filePath = activePhoto.filePath;
    const snapshotRecipe = deepCloneRecipe(effectiveRecipe);
    const snapshotOpt = hasActiveOpticalLab(activeOpticalLab)
      ? normalizeOpticalLab(activeOpticalLab)
      : undefined;
    const snapshotAi = Object.keys(activeAiProgram).length > 0 ? activeAiProgram : undefined;

    const timer = window.setTimeout(() => {
      void albaBridge
        .masterlabSoftProof(filePath, softProofSpace, {
          recipe: snapshotRecipe,
          maxEdge: 1280,
          opticalLab: snapshotOpt,
          aiProgram: snapshotAi,
        })
        .then((res) => {
          if (softProofRevRef.current !== rev) return;
          if (res.ok) {
            setDesktopSoftProofOog(res.data.out_of_gamut_pct);
            setDesktopSoftProofWarningUrl(res.data.warning_data_url ?? null);
          } else {
            setDesktopSoftProofOog(null);
            setDesktopSoftProofWarningUrl(null);
          }
        })
        .catch(() => {
          if (softProofRevRef.current !== rev) return;
          setDesktopSoftProofOog(null);
          setDesktopSoftProofWarningUrl(null);
        });
    }, 250);
    return () => {
      softProofRevRef.current += 1;
      window.clearTimeout(timer);
    };
  }, [
    activePhoto.id,
    activePhoto.filePath,
    activeBranch.id,
    effectiveRecipe,
    activeOpticalLab,
    activeAiProgram,
    softProofSpace,
  ]);

  const effectiveSoftProofOog = desktopSoftProofOog ?? softProofAnalysis.outOfGamutPct;

  // 软打样按钮标签动态变动时立刻通知底部液态玻璃宿主机重测尺寸，确保按钮文案始终单行完整可见
  useEffect(() => {
    const btn = softProofBtnRef.current;
    const host = btn?.closest("[data-glass-host]");
    if (host) {
      host.dispatchEvent(new Event("glass-measure"));
    }
  }, [softProofSpace, effectiveSoftProofOog]);

  const cycleSoftProof = useCallback(() => {
    setSoftProofSpace((cur) => {
      const idx = SOFT_PROOF_ORDER.indexOf(cur);
      const next = SOFT_PROOF_ORDER[(idx + 1) % SOFT_PROOF_ORDER.length];
      const names: Record<SoftProofSpace, string> = {
        off: "关闭色彩预览",
        srgb: "sRGB（网页通用）",
        "display-p3": "Display P3（广色域屏）",
        "adobe-rgb": "AdobeRGB（专业印刷）",
        "fine-art-paper": "艺术微喷纸张",
      };
      flashToast(`色彩预览 (S)：${names[next]}`);
      return next;
    });
  }, [flashToast]);

  const switchWorkspaceMode = useCallback(
    (mode: WorkspaceMode) => {
      setWorkspaceMode(mode);
      if (mode === "instant") {
        setRightDevelopOpen(true);
        setRightTab("develop");
        setToolMode("develop");
        setHyperLabOpen(false);
        flashToast("已切换：快速修图");
      } else if (mode === "pro") {
        setRightDevelopOpen(true);
        setHyperLabOpen(false);
        flashToast("已切换：专业调色");
      } else {
        setHyperLabOpen(true);
        flashToast("已进入：创意工坊");
      }
    },
    [flashToast],
  );

  // 实时计算直方图
  const histogramStats = useMemo(() => {
    if (!activeScene) {
      return {
        binsR: new Array<number>(64).fill(0),
        binsG: new Array<number>(64).fill(0),
        binsB: new Array<number>(64).fill(0),
        clipHighR: 0,
        clipHighG: 0,
        clipHighB: 0,
        clipLowPct: 0,
      };
    }
    return computeHistogramFromScene(activeScene, effectiveRecipe, showOriginal);
  }, [activeScene, effectiveRecipe, showOriginal]);

  // 切换折叠模块
  const toggleSection = (key: SectionKey) => {
    setOpenSections((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  // ── 真实动态故事线记录器（按 assetId::branchId 独立追加；同步更新 Ref 供 WAL 即时落盘） ──
  const appendStoryboardSteps = useCallback(
    (
      branchKey: string,
      baseForStep0: DevelopRecipe,
      newSteps: AiWhiteboxStep[],
    ): { base: DevelopRecipe; steps: AiWhiteboxStep[]; index: number } => {
      const nextBase = storyBaseByBranchRef.current[branchKey] ?? deepCloneRecipe(baseForStep0);
      const curSteps = storyStepsByBranchRef.current[branchKey] ?? [];
      if (newSteps.length === 0) {
        return {
          base: nextBase,
          steps: curSteps,
          index: storyIndexByBranchRef.current[branchKey] ?? curSteps.length,
        };
      }
      const merged = [...curSteps, ...newSteps];
      const nextIndex = merged.length;
      if (!storyBaseByBranchRef.current[branchKey]) {
        const nextBaseMap = { ...storyBaseByBranchRef.current, [branchKey]: nextBase };
        storyBaseByBranchRef.current = nextBaseMap;
        setStoryBaseByBranch(nextBaseMap);
      }
      const nextStepsMap = { ...storyStepsByBranchRef.current, [branchKey]: merged };
      storyStepsByBranchRef.current = nextStepsMap;
      setStoryStepsByBranch(nextStepsMap);
      const nextIdxMap = { ...storyIndexByBranchRef.current, [branchKey]: nextIndex };
      storyIndexByBranchRef.current = nextIdxMap;
      setStoryIndexByBranch(nextIdxMap);
      return { base: nextBase, steps: merged, index: nextIndex };
    },
    [],
  );

  // ── 手势合并撤销 & 自动动态故事线记录（彻底解决滑块拖动 Ctrl+Z 失效！） ──
  const gestureRef = useRef<{
    branchKey: string;
    startRecipe: DevelopRecipe;
    label?: string;
    timer: number | null;
  } | null>(null);

  const flushRecipeGesture = useCallback(() => {
    const g = gestureRef.current;
    if (!g) return;
    if (g.timer !== null) {
      window.clearTimeout(g.timer);
    }
    gestureRef.current = null;
    let currentRecipe: DevelopRecipe | null = null;
    if (g.branchKey === activeBranchKeyRef.current) {
      currentRecipe = activeRecipeRef.current;
    } else {
      const sepIdx = g.branchKey.indexOf("::");
      if (sepIdx > 0) {
        const pid = g.branchKey.slice(0, sepIdx);
        const bid = g.branchKey.slice(sepIdx + 2);
        const target = photosRef.current.find((p) => p.id === pid)?.branches.find((b) => b.id === bid);
        if (target) currentRecipe = target.recipe;
      }
    }
    if (!currentRecipe) return;
    const step = buildDiffStoryboardStep(g.startRecipe, currentRecipe, {
      label: g.label,
      author: "human",
      timestamp: nowClock(),
    });
    if (step) {
      appendStoryboardSteps(g.branchKey, g.startRecipe, [step]);
    }
  }, [appendStoryboardSteps]);

  // R4-03：重扫/切目录/切图前同步收束手势与 WAL 防抖定时器，并立即将最新内存脏分支写入 localStorage WAL v3
  const flushPendingEditsAndWal = useCallback(
    (opts?: { flushGesture?: boolean }) => {
      if (walFlushTimerRef.current !== null) {
        window.clearTimeout(walFlushTimerRef.current);
        walFlushTimerRef.current = null;
      }
      if (opts?.flushGesture !== false) {
        flushRecipeGesture();
      }
      const allPhotos = photosRef.current;
      const curActivePhoto =
        allPhotos.find((p) => p.id === activePhotoIdRef.current) ?? activePhotoRef.current;
      const curActiveBranch = curActivePhoto
        ? (curActivePhoto.branches.find((b) => b.id === activeBranchRef.current?.id) ??
            curActivePhoto.branches.find((b) => b.id === curActivePhoto.activeBranchId) ??
            activeBranchRef.current)
        : activeBranchRef.current;

      for (const p of allPhotos) {
        for (const b of p.branches) {
          if (curActivePhoto && curActiveBranch && p.id === curActivePhoto.id && b.id === curActiveBranch.id) {
            continue;
          }
          const { seq } = getBranchWalSeq(p, b.id);
          if (seq.dirtySeq > seq.savedSeq) {
            flushBranchWalNow(p, b, { forceWrite: true, updateLastActive: false });
          }
        }
      }
      if (curActivePhoto && curActiveBranch) {
        flushBranchWalNow(curActivePhoto, curActiveBranch);
      }
    },
    [flushBranchWalNow, flushRecipeGesture, getBranchWalSeq],
  );

  // 定向修改指定 (photoId, branchId) 的配方（供异步手机灵感/后台回包安全写回，绝不污染当前已切换的其他照片！）
  const commitRecipeToTarget = useCallback(
    (
      targetPhotoId: string,
      targetBranchId: string,
      updater: (prev: DevelopRecipe) => DevelopRecipe,
      pushUndo = true,
      stepMeta?: {
        label?: string;
        reason?: string;
        author: "human" | "ai" | "mobile" | "preset";
        modelName?: string;
        toolName?: string;
      },
    ): boolean => {
      const targetPhoto = photosRef.current.find((p) => p.id === targetPhotoId);
      if (!targetPhoto) return false;
      const targetBranch = targetPhoto.branches.find((b) => b.id === targetBranchId);
      if (!targetBranch) return false;

      const isActiveTarget =
        targetPhotoId === activePhotoRef.current.id &&
        targetBranchId === activeBranchRef.current.id;
      if (isActiveTarget) {
        setBakedPreview(null);
      }

      const targetBranchKey = `${targetPhoto.id}::${targetBranch.id}`;
      const beforeRecipe = deepCloneRecipe(targetBranch.recipe);
      const nextRecipe = normalizeRecipe(updater(beforeRecipe));

      bumpBranchDirtyAndRevision(targetPhoto, targetBranch.id);

      if (pushUndo) {
        if (gestureRef.current && gestureRef.current.branchKey === targetBranchKey) {
          if (gestureRef.current.timer !== null) window.clearTimeout(gestureRef.current.timer);
          gestureRef.current = null;
        }
        const fullBefore = captureBranchSnapshot(targetBranchKey, targetBranch);
        setUndoStacksByBranch((prev) => ({
          ...prev,
          [targetBranchKey]: [...(prev[targetBranchKey] ?? []).slice(-49), fullBefore],
        }));
        setRedoStacksByBranch((prev) => ({ ...prev, [targetBranchKey]: [] }));
      }

      const updatedBranch: RecipeBranch = { ...targetBranch, recipe: nextRecipe };
      const updatedPhotos = photosRef.current.map((p) => {
        if (p.id !== targetPhotoId) return p;
        return {
          ...p,
          branches: p.branches.map((b) => (b.id === targetBranchId ? updatedBranch : b)),
        };
      });
      photosRef.current = updatedPhotos;
      const updatedTargetPhoto =
        updatedPhotos.find((p) => p.id === targetPhotoId) ?? targetPhoto;
      if (isActiveTarget) {
        activePhotoRef.current = updatedTargetPhoto;
        activeBranchRef.current = updatedBranch;
        activeRecipeRef.current = nextRecipe;
      }
      setPhotos(updatedPhotos);

      let overrideStoryboard:
        | { base?: DevelopRecipe; steps: AiWhiteboxStep[]; index: number }
        | undefined;
      if (stepMeta) {
        const diffStep = buildDiffStoryboardStep(beforeRecipe, nextRecipe, {
          ...stepMeta,
          timestamp: nowClock(),
        });
        if (diffStep) {
          overrideStoryboard = appendStoryboardSteps(targetBranchKey, beforeRecipe, [diffStep]);
        }
      }

      if (!isActiveTarget) {
        flushBranchWalNow(updatedTargetPhoto, updatedBranch, {
          forceWrite: true,
          updateLastActive: false,
          overrideStoryboard,
        });
      }
      return true;
    },
    [appendStoryboardSteps, bumpBranchDirtyAndRevision, captureBranchSnapshot, flushBranchWalNow],
  );

  // 修改当前照片激活分支的配方（支持 per-branch 全状态原子撤销 + 动态步骤记录）
  const commitRecipe = useCallback(
    (
      updater: (prev: DevelopRecipe) => DevelopRecipe,
      pushUndo = true,
      stepMeta?: {
        label?: string;
        reason?: string;
        author: "human" | "ai" | "mobile" | "preset";
        modelName?: string;
        toolName?: string;
      },
    ) => {
      const targetPhoto = activePhotoRef.current;
      const targetBranch = activeBranchRef.current;
      clearTransientPreview();
      commitRecipeToTarget(targetPhoto.id, targetBranch.id, updater, pushUndo, stepMeta);
    },
    [clearTransientPreview, commitRecipeToTarget],
  );

  // 滑块/曲线/HSL/色轮/蒙版/裁切连续编辑入口：手势起始立刻压全状态栈，松手或停顿 480ms 自动落动态步骤！
  const handlePatchRecipe = useCallback(
    (patch: Partial<DevelopRecipe>, gestureLabel?: string) => {
      clearTransientPreview();
      setBakedPreview(null);
      const branchKey = activeBranchKeyRef.current;
      const curGesture = gestureRef.current;

      if (!curGesture || curGesture.branchKey !== branchKey) {
        if (curGesture) flushRecipeGesture();
        const beforeRecipe = deepCloneRecipe(activeRecipeRef.current);
        const fullBefore = captureBranchSnapshot(branchKey, activeBranchRef.current);
        setUndoStacksByBranch((prev) => ({
          ...prev,
          [branchKey]: [...(prev[branchKey] ?? []).slice(-49), fullBefore],
        }));
        setRedoStacksByBranch((prev) => ({ ...prev, [branchKey]: [] }));
        const timer = window.setTimeout(() => flushRecipeGesture(), 480);
        gestureRef.current = {
          branchKey,
          startRecipe: beforeRecipe,
          label: gestureLabel,
          timer,
        };
      } else {
        if (curGesture.timer !== null) window.clearTimeout(curGesture.timer);
        if (gestureLabel && !curGesture.label) curGesture.label = gestureLabel;
        curGesture.timer = window.setTimeout(() => flushRecipeGesture(), 480);
      }

      commitRecipe((prev) => ({ ...prev, ...patch }), false);
    },
    [captureBranchSnapshot, commitRecipe, flushRecipeGesture],
  );

  // 内部辅助：按分支直接设置光学/AI 附加层（支持显式清空为 undefined，避免 ?? 残留旧值）
  const setBranchExtraLayers = useCallback(
    (
      photoId: string,
      branchId: string,
      patch: {
        opticalLab?: OpticalLabConfig | undefined;
        setOptical?: boolean;
        aiProgram?: AiProgramSpec | undefined;
        setAiProgram?: boolean;
      },
    ) => {
      const updatedPhotos = photosRef.current.map((p) =>
        p.id === photoId
          ? {
              ...p,
              branches: p.branches.map((b) =>
                b.id === branchId
                  ? {
                      ...b,
                      ...(patch.setOptical ? { opticalLab: patch.opticalLab } : {}),
                      ...(patch.setAiProgram ? { aiProgram: patch.aiProgram } : {}),
                    }
                  : b,
              ),
            }
          : p,
      );
      photosRef.current = updatedPhotos;
      if (photoId === activePhotoRef.current.id && branchId === activeBranchRef.current.id) {
        const ap = updatedPhotos.find((p) => p.id === photoId);
        const ab = ap?.branches.find((b) => b.id === branchId);
        if (ap && ab) {
          activePhotoRef.current = ap;
          activeBranchRef.current = ab;
        }
      }
      setPhotos(updatedPhotos);
    },
    [],
  );

  // 更新当前分支的光学实验室 / AiProgram 配置（压全状态撤销栈、增修订号并纳入 WAL 与故事线）
  const handleUpdateBranchOpticalLab = useCallback(
    (next: OpticalLabConfig, pushUndo = true) => {
      const normalized = normalizeOpticalLab(next);
      const curPhoto = activePhotoRef.current;
      const curBranch = activeBranchRef.current;
      const key = `${curPhoto.id}::${curBranch.id}`;
      if (pushUndo) {
        const fullBefore = captureBranchSnapshot(key, curBranch);
        setUndoStacksByBranch((prev) => ({
          ...prev,
          [key]: [...(prev[key] ?? []).slice(-49), fullBefore],
        }));
        setRedoStacksByBranch((prev) => ({ ...prev, [key]: [] }));
      }
      bumpBranchDirtyAndRevision(curPhoto, curBranch.id);
      setBranchExtraLayers(curPhoto.id, curBranch.id, {
        setOptical: true,
        opticalLab: normalized,
      });
    },
    [bumpBranchDirtyAndRevision, captureBranchSnapshot, setBranchExtraLayers],
  );

  const handleUpdateBranchAiProgram = useCallback(
    (next: AiProgramSpec, pushUndo = true) => {
      const curPhoto = activePhotoRef.current;
      const curBranch = activeBranchRef.current;
      const key = `${curPhoto.id}::${curBranch.id}`;
      if (pushUndo) {
        const fullBefore = captureBranchSnapshot(key, curBranch);
        setUndoStacksByBranch((prev) => ({
          ...prev,
          [key]: [...(prev[key] ?? []).slice(-49), fullBefore],
        }));
        setRedoStacksByBranch((prev) => ({ ...prev, [key]: [] }));
      }
      bumpBranchDirtyAndRevision(curPhoto, curBranch.id);
      setBranchExtraLayers(curPhoto.id, curBranch.id, {
        setAiProgram: true,
        aiProgram: Object.keys(next).length > 0 ? next : undefined,
      });
    },
    [bumpBranchDirtyAndRevision, captureBranchSnapshot, setBranchExtraLayers],
  );

  const restoreBranchSnapshot = useCallback(
    (photo: PhotoAsset, branchId: string, branchKey: string, snap: BranchHistorySnapshot) => {
      setBakedPreview(null);
      bumpBranchDirtyAndRevision(photo, branchId);
      const restoredRecipe = deepCloneRecipe(snap.recipe);
      const updatedPhotos = photosRef.current.map((p) => {
        if (p.id !== photo.id) return p;
        return {
          ...p,
          branches: p.branches.map((b) =>
            b.id === branchId
              ? {
                  ...b,
                  recipe: restoredRecipe,
                  opticalLab: snap.opticalLab ? normalizeOpticalLab(snap.opticalLab) : undefined,
                  aiProgram: snap.aiProgram ? JSON.parse(JSON.stringify(snap.aiProgram)) : undefined,
                }
              : b,
          ),
        };
      });
      photosRef.current = updatedPhotos;
      if (photo.id === activePhotoRef.current.id && branchId === activeBranchRef.current.id) {
        const ap = updatedPhotos.find((p) => p.id === photo.id);
        const ab = ap?.branches.find((b) => b.id === branchId);
        if (ap && ab) {
          activePhotoRef.current = ap;
          activeBranchRef.current = ab;
          activeRecipeRef.current = restoredRecipe;
        }
      }
      setPhotos(updatedPhotos);
      const nextPinsMap = { ...pinsByBranchRef.current, [branchKey]: snap.pins.map((p) => ({ ...p })) };
      pinsByBranchRef.current = nextPinsMap;
      setPinsByBranch(nextPinsMap);
      const nextBaseMap = {
        ...storyBaseByBranchRef.current,
        [branchKey]: deepCloneRecipe(snap.storyboardBaseline),
      };
      storyBaseByBranchRef.current = nextBaseMap;
      setStoryBaseByBranch(nextBaseMap);
      const nextStepsMap = {
        ...storyStepsByBranchRef.current,
        [branchKey]: snap.storyboardSteps.map((s) => ({ ...s })),
      };
      storyStepsByBranchRef.current = nextStepsMap;
      setStoryStepsByBranch(nextStepsMap);
      const nextIdxMap = {
        ...storyIndexByBranchRef.current,
        [branchKey]: clampStoryboardIndex(snap.storyboardIndex, snap.storyboardSteps.length),
      };
      storyIndexByBranchRef.current = nextIdxMap;
      setStoryIndexByBranch(nextIdxMap);
    },
    [bumpBranchDirtyAndRevision],
  );

  const handleUndo = useCallback(() => {
    if (gestureRef.current) {
      if (gestureRef.current.timer !== null) window.clearTimeout(gestureRef.current.timer);
      gestureRef.current = null;
    }
    const curPhoto = activePhotoRef.current;
    const curBranch = activeBranchRef.current;
    const key = `${curPhoto.id}::${curBranch.id}`;
    const currentSnap = captureBranchSnapshot(key, curBranch);
    setUndoStacksByBranch((prev) => {
      const st = prev[key] ?? [];
      if (st.length === 0) return prev;
      const previous = st[st.length - 1];
      setRedoStacksByBranch((rPrev) => ({
        ...rPrev,
        [key]: [...(rPrev[key] ?? []).slice(-49), currentSnap],
      }));
      restoreBranchSnapshot(curPhoto, curBranch.id, key, previous);
      return { ...prev, [key]: st.slice(0, -1) };
    });
  }, [captureBranchSnapshot, restoreBranchSnapshot]);

  const handleRedo = useCallback(() => {
    if (gestureRef.current) {
      if (gestureRef.current.timer !== null) window.clearTimeout(gestureRef.current.timer);
      gestureRef.current = null;
    }
    const curPhoto = activePhotoRef.current;
    const curBranch = activeBranchRef.current;
    const key = `${curPhoto.id}::${curBranch.id}`;
    const currentSnap = captureBranchSnapshot(key, curBranch);
    setRedoStacksByBranch((prev) => {
      const st = prev[key] ?? [];
      if (st.length === 0) return prev;
      const next = st[st.length - 1];
      setUndoStacksByBranch((uPrev) => ({
        ...uPrev,
        [key]: [...(uPrev[key] ?? []).slice(-49), currentSnap],
      }));
      restoreBranchSnapshot(curPhoto, curBranch.id, key, next);
      return { ...prev, [key]: st.slice(0, -1) };
    });
  }, [captureBranchSnapshot, restoreBranchSnapshot]);

  // R9-01：同步推进指定分支已确认的磁盘修订号（同时更新 ref 与 state，避免连续保存读到旧值）
  const syncBranchDiskRevision = useCallback(
    (photoId: string, branchId: string, nextRevision: number) => {
      if (!Number.isFinite(nextRevision) || nextRevision < 0) return;
      const bKey = `${photoId}::${branchId}`;
      const confirmed = Math.max(diskRevisionByBranchRef.current[bKey] ?? 0, nextRevision);
      diskRevisionByBranchRef.current[bKey] = confirmed;
      let changedRef = false;
      const updatedPhotos = photosRef.current.map((p) => {
        if (p.id !== photoId) return p;
        let branchChanged = false;
        const nextBranches = p.branches.map((b) => {
          if (b.id !== branchId) return b;
          const nextRev = Math.max(b.diskBranchRevision ?? 0, confirmed);
          if (b.diskBranchRevision === nextRev) return b;
          branchChanged = true;
          return { ...b, diskBranchRevision: nextRev };
        });
        if (!branchChanged) return p;
        changedRef = true;
        return { ...p, branches: nextBranches };
      });
      if (changedRef) {
        photosRef.current = updatedPhotos;
        if (activePhotoRef.current.id === photoId) {
          const ap = updatedPhotos.find((p) => p.id === photoId);
          if (ap) activePhotoRef.current = ap;
          if (activeBranchRef.current.id === branchId) {
            const ab = ap?.branches.find((b) => b.id === branchId);
            if (ab) activeBranchRef.current = ab;
          }
        }
        setPhotos((prev) =>
          prev.map((p) => {
            if (p.id !== photoId) return p;
            return {
              ...p,
              branches: p.branches.map((b) =>
                b.id === branchId
                  ? { ...b, diskBranchRevision: Math.max(b.diskBranchRevision ?? 0, confirmed) }
                  : b,
              ),
            };
          }),
        );
      }
    },
    [],
  );

  // R8-01：同一 (assetKey, branchId) 严格串行写盘；不同照片/不同分支互不阻塞可并行
  const dispatchBranchSave = useCallback(
    (job: BranchSaveJob) => {
      const slot = branchSaveChainRef.current.get(job.queueKey) ?? { inFlight: true };
      slot.inFlight = true;
      branchSaveChainRef.current.set(job.queueKey, slot);

      void albaBridge
        .saveSidecarRecipe(job.filePath, job.assetId, job.label, job.recipe, job.extra)
        .then((r) => {
          const latestPhoto =
            photosRef.current.find((p) => p.id === job.savedPhotoId) ?? job.snapshotPhoto;
          const latestBranch =
            latestPhoto.branches.find((b) => b.id === job.savedBranchId) ?? job.snapshotBranch;
          const savedBKey = `${latestPhoto.id}::${latestBranch.id}`;
          const curDiskRev = Math.max(
            latestBranch.diskBranchRevision ?? 0,
            diskRevisionByBranchRef.current[savedBKey] ?? 0,
          );
          const isStillActive =
            activePhotoIdRef.current === latestPhoto.id &&
            activeBranchRef.current?.id === job.savedBranchId;
          const liveKey = makeWalEntryKey(latestPhoto.id, latestPhoto.filePath, job.savedBranchId);

          // R9-01：若后端因版本落后拒绝写入（stale_ignored），绝不推进 savedSeq 或清空暂存！
          if (r.stale_ignored === true) {
            const serverRev =
              typeof r.branch_revision === "number" && Number.isFinite(r.branch_revision)
                ? r.branch_revision
                : 0;
            const nextDiskRev = Math.max(curDiskRev, serverRev);
            syncBranchDiskRevision(latestPhoto.id, latestBranch.id, nextDiskRev);
            const currentSlot = branchSaveChainRef.current.get(job.queueKey);
            if (currentSlot?.pending) {
              // 取消尚未经用户确认的排队写入，避免静默覆盖较新的磁盘版本
              currentSlot.pending = undefined;
            }
            const liveSeq =
              walSeqByBranchRef.current[liveKey] ?? walSeqByBranchRef.current[job.saveWKey];
            if (liveSeq && liveSeq.dirtySeq > liveSeq.savedSeq) {
              flushBranchWalNow(latestPhoto, latestBranch, {
                forceWrite: true,
                updateLastActive: isStillActive,
                pruneCleanOnQuota: true,
                allowCompactFallback: true,
              });
            }
            flashToast("检测到该版本已有更新的保存记录，已保留你的当前改动，再按 Ctrl+S 即可覆盖保存");
            return;
          }

          const nextDiskRev =
            typeof r.branch_revision === "number" && Number.isFinite(r.branch_revision)
              ? Math.max(curDiskRev, r.branch_revision)
              : Math.max(curDiskRev, job.extra.expectedBranchRevision) + 1;
          syncBranchDiskRevision(latestPhoto.id, latestBranch.id, nextDiskRev);

          // R5-01：实时按 (assetId, branchId) 取当前活的序号对象，只确认本次发出的 sentDirtySeq
          const liveSeq =
            walSeqByBranchRef.current[liveKey] ??
            walSeqByBranchRef.current[job.saveWKey] ??
            (walSeqByBranchRef.current[liveKey] = { dirtySeq: job.sentDirtySeq, savedSeq: 0 });
          liveSeq.savedSeq = Math.max(liveSeq.savedSeq, job.sentDirtySeq);
          const hasPending = Boolean(branchSaveChainRef.current.get(job.queueKey)?.pending);
          if (walFlushTimerRef.current !== null && !hasPending) {
            window.clearTimeout(walFlushTimerRef.current);
            walFlushTimerRef.current = null;
          }
          // R6-01：同步清理 pendingWalStoreRef 中已被本次保存覆盖的旧条目，避免同会话回退读到旧脏记录
          if (pendingWalStoreRef.current) {
            const normSavedId = latestPhoto.id.trim();
            const normSavedPath = normalizeAssetPathKey(latestPhoto.filePath);
            const remaining = { ...pendingWalStoreRef.current.entries };
            let changed = false;
            for (const [k, v] of Object.entries(remaining)) {
              const sameAsset =
                v.assetId && normSavedId && normSavedId !== "unknown"
                  ? v.assetId.trim() === normSavedId
                  : Boolean(
                      !v.assetId &&
                        normSavedPath &&
                        normalizeAssetPathKey(v.filePath) === normSavedPath,
                    );
              if (sameAsset && v.branchId === job.savedBranchId && v.dirtySeq <= liveSeq.savedSeq) {
                delete remaining[k];
                changed = true;
              }
            }
            if (changed) {
              pendingWalStoreRef.current = { ...pendingWalStoreRef.current, entries: remaining };
            }
          }
          const clock = nowClock();
          if (liveSeq.dirtySeq <= liveSeq.savedSeq && !hasPending) {
            const cleared = clearSavedSessionWalEntry(
              latestPhoto.id,
              latestPhoto.filePath,
              job.savedBranchId,
              liveSeq.savedSeq,
              { updateLastActive: isStillActive, updatedAt: clock },
            );
            if (cleared) {
              const memPrev = inMemoryDirtyBranchesRef.current.get(savedBKey);
              if (!memPrev || memPrev.dirtySeq <= liveSeq.savedSeq) {
                inMemoryDirtyBranchesRef.current.delete(savedBKey);
              }
              if (isStillActive) {
                inMemoryLastActiveRef.current = null;
              }
              setWalStatus("ready");
              setWalSavedAt(clock);
            } else {
              inMemoryDirtyBranchesRef.current.set(savedBKey, {
                assetId: latestPhoto.id,
                filePath: latestPhoto.filePath ?? null,
                photoFilename: latestPhoto.filename,
                branchId: latestBranch.id,
                parentId: latestBranch.parentId ?? null,
                branchLabel: latestBranch.label,
                recipe: deepCloneRecipe(latestBranch.recipe),
                dirtySeq: liveSeq.dirtySeq,
                savedSeq: liveSeq.savedSeq,
                updatedAt: clock,
              });
              setWalStatus("unavailable");
            }
          } else {
            // 保存回执到达前用户又做了新编辑或队列中已有更新的待写快照：
            // 优先写入最新脏条目（允许裁剪其他干净条目与降级精简版）；若仍超限，强制清除已被本次保存覆盖的旧条目
            flushBranchWalNow(latestPhoto, latestBranch, {
              forceWrite: true,
              updateLastActive: isStillActive,
              pruneCleanOnQuota: true,
              allowCompactFallback: true,
              invalidateStaleMaxSavedSeq: liveSeq.savedSeq,
            });
          }
          if (!hasPending) {
            flashToast(`已保存修图方案「${job.savedBranchLabel}」：${r.sidecar_path}`);
          }
        })
        .catch((e) => {
          // 写盘失败绝不推进 savedSeq 或静默标干净，立即冲刷当前最新脏快照以便重载或再次 Ctrl+S 完整恢复
          const latestPhoto =
            photosRef.current.find((p) => p.id === job.savedPhotoId) ?? job.snapshotPhoto;
          const latestBranch =
            latestPhoto.branches.find((b) => b.id === job.savedBranchId) ?? job.snapshotBranch;
          const isStillActive =
            activePhotoIdRef.current === latestPhoto.id &&
            activeBranchRef.current?.id === job.savedBranchId;
          const liveKey = makeWalEntryKey(latestPhoto.id, latestPhoto.filePath, job.savedBranchId);
          const liveSeq =
            walSeqByBranchRef.current[liveKey] ?? walSeqByBranchRef.current[job.saveWKey];
          if (liveSeq && liveSeq.dirtySeq > liveSeq.savedSeq) {
            flushBranchWalNow(latestPhoto, latestBranch, {
              forceWrite: true,
              updateLastActive: isStillActive,
              pruneCleanOnQuota: true,
              allowCompactFallback: true,
            });
          }
          flashToast(`保存修图方案失败：${String(e)}`);
        })
        .finally(() => {
          const entry = branchSaveChainRef.current.get(job.queueKey);
          if (entry?.pending) {
            const nextJob = entry.pending;
            entry.pending = undefined;
            const nextBKey = `${nextJob.savedPhotoId}::${nextJob.savedBranchId}`;
            const latestConfirmedRev = diskRevisionByBranchRef.current[nextBKey] ?? 0;
            if (latestConfirmedRev > nextJob.extra.expectedBranchRevision) {
              nextJob.extra = {
                ...nextJob.extra,
                expectedBranchRevision: latestConfirmedRev,
              };
            }
            dispatchBranchSave(nextJob);
          } else {
            branchSaveChainRef.current.delete(job.queueKey);
          }
        });
    },
    [flashToast, flushBranchWalNow, syncBranchDiskRevision],
  );

  // 原子保存当前分支 `.alba.json` 侧车（Ctrl+S 与命令面板共用；成功回执立刻冲刷 WAL savedSeq = dirtySeq）
  const handleSaveActiveSidecar = useCallback(() => {
    flushRecipeGesture();
    const curPhoto = activePhotoRef.current;
    const curBranch = activeBranchRef.current;
    const curOpt = normalizeOpticalLab(curBranch.opticalLab);
    const curAi = curBranch.aiProgram ?? {};
    const bKey = `${curPhoto.id}::${curBranch.id}`;
    const rawSteps = storyStepsByBranchRef.current[bKey] ?? [];
    const rawIdx = storyIndexByBranchRef.current[bKey] ?? rawSteps.length;
    const baseExtras = storyBaseExtrasByBranchRef.current[bKey];
    const baseRecipe =
      storyBaseByBranchRef.current[bKey] ??
      (rawSteps.length > 0 && rawSteps[0].baseSnapshot
        ? normalizeRecipe(rawSteps[0].baseSnapshot)
        : deepCloneRecipe(curBranch.recipe));
    const reconciled = reconcileStoryboardTail(
      rawSteps,
      baseRecipe,
      baseExtras,
      curBranch.recipe,
      curBranch.opticalLab,
      curBranch.aiProgram,
      rawIdx,
      { labelPrefix: "恢复未保存编辑 · ", timestamp: nowClock() },
    );
    const steps = reconciled.steps;
    const idx = clampStoryboardIndex(reconciled.index, steps.length);
    if (reconciled.appended) {
      if (!storyBaseByBranchRef.current[bKey]) {
        const nextBaseMap = { ...storyBaseByBranchRef.current, [bKey]: reconciled.baseline };
        storyBaseByBranchRef.current = nextBaseMap;
        setStoryBaseByBranch(nextBaseMap);
      }
      const nextStepsMap = { ...storyStepsByBranchRef.current, [bKey]: steps };
      storyStepsByBranchRef.current = nextStepsMap;
      setStoryStepsByBranch(nextStepsMap);
    }
    if (reconciled.appended || idx !== rawIdx) {
      const nextIdxMap = { ...storyIndexByBranchRef.current, [bKey]: idx };
      storyIndexByBranchRef.current = nextIdxMap;
      setStoryIndexByBranch(nextIdxMap);
    }
    const optActive = hasActiveOpticalLab(curOpt);
    const aiActive = Object.keys(curAi).length > 0;
    const stepsActive = steps.length > 0;

    if (!albaBridge.isDesktop() || !curPhoto.filePath) {
      flushBranchWalNow(curPhoto, curBranch, {
        forceWrite: true,
        allowCompactFallback: true,
        pruneCleanOnQuota: true,
      });
      flashToast("演示图已自动暂存；打开本机照片后按 Ctrl+S 可自动保存到同目录修图记录（不改原片）");
      return;
    }
    // R10-01：排队或派发真实写盘前同步写入与本次提交一致的脏暂存（容量不足时复用精简尾步降级），
    // 确保按下 Ctrl+S 后即使立即重载页面也绝不丢失尚未落盘的编辑与步骤。
    if (walFlushTimerRef.current !== null) {
      window.clearTimeout(walFlushTimerRef.current);
      walFlushTimerRef.current = null;
    }
    flushBranchWalNow(curPhoto, curBranch, {
      forceWrite: true,
      allowCompactFallback: true,
      pruneCleanOnQuota: true,
      overrideStoryboard: { base: baseRecipe, steps, index: idx },
    });
    const { wKey: saveWKey, seq } = getBranchWalSeq(curPhoto, curBranch.id);
    const sentDirtySeq = seq.dirtySeq;
    const queueKey = saveWKey;
    clientWriteSeqRef.current += 1;
    const clientWriteSeq = clientWriteSeqRef.current;
    const expectedBranchRevision = Math.max(
      curBranch.diskBranchRevision ?? 0,
      diskRevisionByBranchRef.current[bKey] ?? 0,
    );
    const job: BranchSaveJob = {
      queueKey,
      saveWKey,
      savedPhotoId: curPhoto.id,
      savedBranchId: curBranch.id,
      savedBranchLabel: curBranch.label,
      filePath: curPhoto.filePath,
      assetId: curPhoto.id,
      label: curBranch.label,
      recipe: deepCloneRecipe(curBranch.recipe),
      extra: {
        branchId: curBranch.id,
        parentId: curBranch.parentId,
        opticalLab: optActive ? normalizeOpticalLab(curOpt) : null,
        aiProgram: aiActive ? (JSON.parse(JSON.stringify(curAi)) as AiProgramSpec) : null,
        baselineOpticalLab: baseExtras?.opticalLab ? normalizeOpticalLab(baseExtras.opticalLab) : null,
        baselineAiProgram: baseExtras?.aiProgram
          ? (JSON.parse(JSON.stringify(baseExtras.aiProgram)) as AiProgramSpec)
          : null,
        storyboardSteps: stepsActive ? steps.map((s) => ({ ...s })) : [],
        storyboardIndex: stepsActive ? idx : 0,
        clearOpticalLab: !optActive,
        clearAiProgram: !aiActive,
        clearStoryboardSteps: !stepsActive,
        clientSessionId: clientSessionIdRef.current,
        clientWriteSeq,
        expectedBranchRevision,
      },
      sentDirtySeq,
      snapshotPhoto: curPhoto,
      snapshotBranch: curBranch,
    };
    const existingSlot = branchSaveChainRef.current.get(queueKey);
    if (existingSlot?.inFlight) {
      // 同照片同分支已有写盘在途：覆写 pending 为最新快照，自动合并中间冗余保存
      existingSlot.pending = job;
      return;
    }
    branchSaveChainRef.current.set(queueKey, { inFlight: true });
    dispatchBranchSave(job);
  }, [dispatchBranchSave, flashToast, flushBranchWalNow, flushRecipeGesture, getBranchWalSeq]);

  // 切图前立即冲刷当前分支 WAL，确保未保存编辑绝不丢失
  const selectPhotoSafely = useCallback(
    (nextPhotoId: string) => {
      if (nextPhotoId === activePhotoRef.current.id) return;
      flushPendingEditsAndWal();
      const nextPhoto = photosRef.current.find((p) => p.id === nextPhotoId);
      if (nextPhoto) {
        activePhotoIdRef.current = nextPhoto.id;
        activePhotoRef.current = nextPhoto;
        const nextBranch =
          nextPhoto.branches.find((b) => b.id === nextPhoto.activeBranchId) ?? nextPhoto.branches[0];
        if (nextBranch) {
          activeBranchRef.current = nextBranch;
          activeRecipeRef.current = nextBranch.recipe;
          activeBranchKeyRef.current = `${nextPhoto.id}::${nextBranch.id}`;
          const nextBKey = activeBranchKeyRef.current;
          const storedIdx = storyIndexByBranchRef.current[nextBKey];
          if (typeof storedIdx === "number") {
            const clamped = clampStoryboardIndex(storedIdx, (storyStepsByBranchRef.current[nextBKey] ?? []).length);
            if (clamped !== storedIdx) {
              const nextIdxMap = { ...storyIndexByBranchRef.current, [nextBKey]: clamped };
              storyIndexByBranchRef.current = nextIdxMap;
              setStoryIndexByBranch(nextIdxMap);
            }
          }
        }
      }
      setActivePhotoId(nextPhotoId);
    },
    [flushPendingEditsAndWal],
  );

  // 左右方向键切图辅助列表
  const navigablePhotos = useMemo(
    () =>
      photos.filter((p) => {
        if (activeAlbumId === "trash") return Boolean(p.trashedAt);
        if (p.trashedAt) return false;
        if (activeAlbumId === "all") {
          if (p.isDemoSample) return false;
        } else if (p.albumId !== activeAlbumId) {
          return false;
        }
        if (p.rating < minRatingFilter) return false;
        if (flagFilter !== "all" && p.flag !== flagFilter) return false;
        return true;
      }),
    [photos, activeAlbumId, minRatingFilter, flagFilter],
  );

  const stepPhoto = useCallback(
    (delta: number) => {
      if (navigablePhotos.length <= 1) return;
      const idx = navigablePhotos.findIndex((p) => p.id === activePhoto.id);
      const nextIdx =
        idx < 0
          ? 0
          : (idx + delta + navigablePhotos.length) % navigablePhotos.length;
      const next = navigablePhotos[nextIdx];
      if (next) {
        selectPhotoSafely(next.id);
      }
    },
    [navigablePhotos, activePhoto.id, selectPhotoSafely],
  );

  const activateTool = useCallback(
    (next: DarkroomToolMode) => {
      if (workspaceMode === "instant" && next !== "develop") {
        setWorkspaceMode("pro");
      }
      if (next === "pin") {
        if (typeof window === "undefined" || window.innerWidth > 1280) {
          setRightDevelopOpen(true);
          setRightTab("develop");
        }
        openAiDrawer();
      } else {
        setRightDevelopOpen(true);
        setRightTab("develop");
      }
      if (next !== "develop" && viewMode !== "darkroom") {
        setViewMode("darkroom");
      }
      setToolMode((cur) => (cur === next && next !== "develop" ? "develop" : next));
    },
    [openAiDrawer, viewMode, workspaceMode],
  );

  // ── 全局暗房快捷键（修复 range/checkbox 拦截问题 + 中文输入法 code 兜底 + Ctrl+S / Left / Right） ──
  useEffect(() => {
    const isTextTyping = (target: EventTarget | null) => {
      if (!(target instanceof HTMLElement)) return false;
      if (target.isContentEditable) return true;
      const tag = target.tagName;
      if (tag === "TEXTAREA" || tag === "SELECT") return true;
      if (tag === "INPUT") {
        const t = (target as HTMLInputElement).type.toLowerCase();
        // range / checkbox / radio / button 不应屏蔽快捷键！
        return !["range", "checkbox", "radio", "button", "submit", "reset", "file", "color"].includes(t);
      }
      return false;
    };

    const onKeyDown = (e: KeyboardEvent) => {
      const k = e.key.toLowerCase();
      const code = e.code;

      if (e.altKey && !e.ctrlKey && !e.metaKey) {
        if (k === "1" || code === "Digit1") {
          e.preventDefault();
          switchWorkspaceMode("instant");
          return;
        }
        if (k === "2" || code === "Digit2") {
          e.preventDefault();
          switchWorkspaceMode("pro");
          return;
        }
        if (k === "3" || code === "Digit3") {
          e.preventDefault();
          if (hyperLabOpen) {
            setHyperLabOpen(false);
            setWorkspaceMode((m) => (m === "hyperlab" ? "pro" : m));
          } else {
            switchWorkspaceMode("hyperlab");
          }
          return;
        }
      }
      if ((e.ctrlKey || e.metaKey) && (k === "s" || code === "KeyS")) {
        e.preventDefault();
        handleSaveActiveSidecar();
        return;
      }
      if ((e.ctrlKey || e.metaKey) && (k === "k" || code === "KeyK")) {
        e.preventDefault();
        setPaletteOpen((v) => !v);
        return;
      }
      if ((e.ctrlKey || e.metaKey) && (k === "e" || code === "KeyE")) {
        e.preventDefault();
        setExportModalOpen((v) => !v);
        return;
      }
      if ((e.ctrlKey || e.metaKey) && (k === "z" || code === "KeyZ")) {
        if (isTextTyping(e.target)) return;
        e.preventDefault();
        if (e.shiftKey) handleRedo();
        else handleUndo();
        return;
      }
      if ((e.ctrlKey || e.metaKey) && (k === "y" || code === "KeyY")) {
        if (isTextTyping(e.target)) return;
        e.preventDefault();
        handleRedo();
        return;
      }
      if (e.key === "Escape") {
        setPaletteOpen(false);
        setFeedbackOpen(false);
        setExportModalOpen(false);
        setSyncModalOpen(false);
        setCreativeModalOpen(false);
        if (hyperLabOpen) {
          setHyperLabOpen(false);
          if (workspaceMode === "hyperlab") setWorkspaceMode("pro");
        }
        if (toolMode !== "develop") {
          setToolMode("develop");
        }
        return;
      }
      if (
        paletteOpen ||
        feedbackOpen ||
        exportModalOpen ||
        syncModalOpen ||
        creativeModalOpen ||
        hyperLabOpen
      ) {
        return;
      }
      if (isTextTyping(e.target) || e.ctrlKey || e.metaKey || e.altKey) return;

      if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        const focusedNodes: Array<EventTarget | null> = [e.target, document.activeElement];
        const onInteractiveControl = focusedNodes.some((node) => {
          if (!(node instanceof HTMLElement)) return false;
          if (node.isContentEditable) return true;
          return node.tagName === "INPUT" || node.tagName === "TEXTAREA" || node.tagName === "SELECT";
        });
        if (onInteractiveControl) return;
        e.preventDefault();
        stepPhoto(e.key === "ArrowLeft" ? -1 : 1);
        return;
      }

      if ((k === "z" || code === "KeyZ") && !e.repeat) {
        setLoupe((prev) => ({ ...prev, active: true }));
      } else if ((e.key === "\\" || code === "Backslash") && !e.repeat) {
        setShowOriginal(true);
      } else if (k === "b" || code === "KeyB") {
        setTheme((t) => {
          const next = t === "night" ? "day" : "night";
          flashToast(
            next === "day"
              ? "已切换：浅色明亮界面"
              : "已切换：深色暗房界面",
          );
          return next;
        });
      } else if (k === "s" || code === "KeyS") {
        e.preventDefault();
        cycleSoftProof();
      } else if (k === "r" || code === "KeyR") {
        activateTool("crop");
      } else if (k === "q" || code === "KeyQ") {
        activateTool("spot");
      } else if (k === "k" || code === "KeyK") {
        activateTool("mask");
      } else if (k === "o" || code === "KeyO") {
        setShowMaskOverlay((v) => {
          const next = !v;
          flashToast(next ? "已开启选区红色叠加预览 (O)" : "已关闭选区红色叠加预览 (O)");
          return next;
        });
      } else if (k === "1" || code === "Digit1") {
        setViewMode("darkroom");
      } else if (k === "2" || code === "Digit2") {
        setViewMode("split2");
      } else if (k === "4" || code === "Digit4") {
        setViewMode("split4");
      } else if (k === "g" || code === "KeyG") {
        setViewMode("gallery");
      } else if (k === "m" || code === "KeyM") {
        setViewMode("genemap");
      } else if (k === "a" || code === "KeyA") {
        toggleAiDrawer();
      } else if (k === "j" || code === "KeyJ") {
        setShowClipping((v) => !v);
      } else if (e.key === "Tab") {
        e.preventDefault();
        setLeftOpen((prev) => {
          const next = !prev;
          setRightDevelopOpen(next);
          return next;
        });
      } else if (k === "p" || code === "KeyP") {
        if (viewMode === "gallery") {
          setPhotos((ps) =>
            ps.map((p) => (p.id === activePhoto.id ? { ...p, flag: "pick" } : p)),
          );
          setUserTasteVotes((prev) => ({
            ...prev,
            [activePhoto.id]: { ...prev[activePhoto.id], flag: "pick" },
          }));
          flashToast(`已标旗留用：${activePhoto.filename}`);
        } else {
          activateTool("pin");
          flashToast(
            toolMode === "pin"
              ? "已退出画面标点修图模式"
              : "已进入画面标点修图模式 (P)：点击画面添加标点",
          );
        }
      } else if (k === "x" || code === "KeyX") {
        setPhotos((ps) =>
          ps.map((p) => (p.id === activePhoto.id ? { ...p, flag: "reject" } : p)),
        );
        setUserTasteVotes((prev) => ({
          ...prev,
          [activePhoto.id]: { ...prev[activePhoto.id], flag: "reject" },
        }));
        flashToast(`已标记淘汰：${activePhoto.filename}`);
      }
    };

    const onKeyUp = (e: KeyboardEvent) => {
      if (e.key.toLowerCase() === "z" || e.code === "KeyZ") {
        setLoupe((prev) => ({ ...prev, active: false }));
      } else if (e.key === "\\" || e.code === "Backslash") {
        setShowOriginal(false);
      }
    };

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
    };
  }, [
    activateTool,
    activePhoto.filename,
    activePhoto.id,
    creativeModalOpen,
    cycleSoftProof,
    exportModalOpen,
    feedbackOpen,
    flashToast,
    handleRedo,
    handleSaveActiveSidecar,
    handleUndo,
    hyperLabOpen,
    paletteOpen,
    stepPhoto,
    switchWorkspaceMode,
    syncModalOpen,
    toggleAiDrawer,
    toolMode,
    viewMode,
    workspaceMode,
  ]);

  const rememberFolder = useCallback((folderPath: string) => {
    setRecentFolders((prev) => {
      const next = [folderPath, ...prev.filter((f) => f !== folderPath)].slice(0, 8);
      try {
        localStorage.setItem(RECENT_FOLDERS_STORAGE_KEY, JSON.stringify(next));
      } catch {
        // 忽略本地存储限制
      }
      return next;
    });
  }, []);

  // ── 扫描本机 / NAS RAW 目录（规范资产 ID 去重 + 自动恢复侧车分支树 + 绝不回退演示图） ──
  const handleScanRawFolder = useCallback(
    async (folderPath: string, opts?: { silent?: boolean }) => {
      if (!albaBridge.isDesktop()) {
        if (!opts?.silent) {
          flashToast("网页预览模式无法直接读取本地路径，请使用桌面端 Alba 或「导入图片」");
        }
        return;
      }
      // R4-03：触发扫描前同步收束手势并冲刷 WAL，杜绝防抖窗口内丢失刚归零或编辑的内容
      flushPendingEditsAndWal();
      const scanStart = captureScanStartVersions();
      if (!opts?.silent) {
        flashToast(`正在扫描照片文件夹：${folderPath} …`);
      }
      try {
        const rawScanned = await albaBridge.scanFolder(folderPath, false);
        const { items: scanned, errors: scanErrors } = collectScanErrors(rawScanned);
        if (scanErrors.length > 0) {
          setScanErrorNotice(scanErrors);
        } else {
          setScanErrorNotice(null);
        }
        if (scanned.length === 0) {
          if (!opts?.silent) flashToast(`未在 ${folderPath} 找到 RAW 文件`);
          return;
        }
        rememberFolder(folderPath);
        const folderLabel = folderPath.split(/[\\/]/).filter(Boolean).pop() ?? "本机目录";
        const newAlbumId = `alb-scan-${Date.now()}`;
        setAlbums((prev) => [{ id: newAlbumId, name: folderLabel, trashedAt: null }, ...prev]);

        const clock = nowClock();
        const loadedScenes: Record<string, GeneratedScene> = {};
        const restoredStepsAll: Record<string, AiWhiteboxStep[]> = {};
        const restoredBaselinesAll: Record<string, DevelopRecipe> = {};
        const restoredIndicesAll: Record<string, number> = {};
        const restoredBaseExtrasAll: Record<string, { opticalLab?: OpticalLabConfig; aiProgram?: AiProgramSpec }> = {};
        const rawAssets: PhotoAsset[] = [];

        for (const item of scanned) {
          if (item.preview_data_url) {
            try {
              loadedScenes[item.asset_id] = await loadImageUrlAsScene(item.preview_data_url);
              previewStatusRef.current.set(item.asset_id, "done");
            } catch {
              // 忽略无法直接解析的嵌入缩略图，留给按需 loadAssetPreview 补齐
            }
          }
          const { asset, restoredSteps, restoredBaselines, restoredIndices, restoredBaseExtras } =
            buildAssetFromScannedDto(item, newAlbumId, clock);
          Object.assign(restoredStepsAll, restoredSteps);
          Object.assign(restoredBaselinesAll, restoredBaselines);
          Object.assign(restoredIndicesAll, restoredIndices);
          Object.assign(restoredBaseExtrasAll, restoredBaseExtras);
          rawAssets.push(asset);
        }

        // R4-03：慢扫描期间若用户继续修改当前照片，回包合并前再次把内存最新脏修订写入 WAL（不强行打断手势）
        flushPendingEditsAndWal({ flushGesture: false });

        // 装载后立刻按 WAL v3 恢复未保存真实编辑（绝不丢修订与曝光！）
        const walRehydrated = rehydrateAssetsWithWal(rawAssets);
        Object.assign(restoredStepsAll, walRehydrated.restoredSteps);
        Object.assign(restoredBaselinesAll, walRehydrated.restoredBaselines);
        Object.assign(restoredIndicesAll, walRehydrated.restoredIndices);
        Object.assign(restoredBaseExtrasAll, walRehydrated.restoredBaseExtras);
        const preserved = preserveLiveBranchesDuringScan(
          walRehydrated.assets,
          scanStart,
          walRehydrated.preferredAssetId,
          {
            restoredStepsAll,
            restoredBaselinesAll,
            restoredIndicesAll,
            restoredBaseExtrasAll,
            restoredPins: walRehydrated.restoredPins,
          },
        );
        const newAssets = preserved.assets;

        if (Object.keys(restoredBaselinesAll).length > 0) {
          const mergedBase = { ...storyBaseByBranchRef.current, ...restoredBaselinesAll };
          storyBaseByBranchRef.current = mergedBase;
          setStoryBaseByBranch(mergedBase);
        }
        if (Object.keys(restoredBaseExtrasAll).length > 0) {
          const mergedExtras = { ...storyBaseExtrasByBranchRef.current, ...restoredBaseExtrasAll };
          storyBaseExtrasByBranchRef.current = mergedExtras;
          setStoryBaseExtrasByBranch(mergedExtras);
        }
        if (Object.keys(restoredStepsAll).length > 0) {
          const mergedSteps = { ...storyStepsByBranchRef.current, ...restoredStepsAll };
          storyStepsByBranchRef.current = mergedSteps;
          setStoryStepsByBranch(mergedSteps);
          const mergedIdx = { ...storyIndexByBranchRef.current };
          for (const [k, steps] of Object.entries(restoredStepsAll)) {
            mergedIdx[k] = clampStoryboardIndex(restoredIndicesAll[k], steps.length);
          }
          storyIndexByBranchRef.current = mergedIdx;
          setStoryIndexByBranch(mergedIdx);
        }
        if (Object.keys(walRehydrated.restoredPins).length > 0) {
          const mergedPins = { ...pinsByBranchRef.current, ...walRehydrated.restoredPins };
          pinsByBranchRef.current = mergedPins;
          setPinsByBranch(mergedPins);
        }

        const incomingIds = new Set(newAssets.map((a) => a.id));
        const incomingPaths = new Set(
          newAssets.map((a) => normalizeAssetPathKey(a.filePath)).filter(Boolean),
        );
        const replacedOldIds = photosRef.current
          .filter(
            (p) =>
              !incomingIds.has(p.id) &&
              p.filePath &&
              incomingPaths.has(normalizeAssetPathKey(p.filePath)),
          )
          .map((p) => p.id);
        const dropIdSet = new Set(replacedOldIds);
        setCustomScenes((prev) =>
          mergeCustomScenesWithLru(prev, loadedScenes, { dropIds: replacedOldIds }),
        );
        const nextPhotos = [
          ...newAssets,
          ...photosRef.current.filter((p) => !incomingIds.has(p.id) && !dropIdSet.has(p.id)),
        ];
        photosRef.current = nextPhotos;
        const nextActivePhotoId = preserved.preferredAssetId ?? newAssets[0].id;
        activePhotoIdRef.current = nextActivePhotoId;
        const nextActivePhoto =
          nextPhotos.find((p) => p.id === nextActivePhotoId) ?? nextPhotos[0];
        if (nextActivePhoto) {
          activePhotoRef.current = nextActivePhoto;
          const nextActiveBranch =
            nextActivePhoto.branches.find((b) => b.id === nextActivePhoto.activeBranchId) ??
            nextActivePhoto.branches[0];
          if (nextActiveBranch) {
            activeBranchRef.current = nextActiveBranch;
            activeRecipeRef.current = nextActiveBranch.recipe;
            activeBranchKeyRef.current = `${nextActivePhoto.id}::${nextActiveBranch.id}`;
          }
        }
        setPhotos(nextPhotos);
        setActiveAlbumId(newAlbumId);
        setActivePhotoId(nextActivePhotoId);
        setViewMode(preserved.preferredAssetId ? "darkroom" : "gallery");
        if (walRehydrated.restoredCount > 0) {
          flashToast(`已恢复未保存编辑：${walRehydrated.restoredSummary}`);
        } else if (scanErrors.length > 0) {
          flashToast(`已导入 ${newAssets.length} 张照片（另有 ${scanErrors.length} 条读取提示）`);
        } else if (!opts?.silent) {
          flashToast(`已导入 ${newAssets.length} 张照片（原片只读保护）`);
        }
      } catch (err) {
        if (!opts?.silent) flashToast(`目录扫描失败：${String(err)}`);
      }
    },
    [captureScanStartVersions, flashToast, flushPendingEditsAndWal, preserveLiveBranchesDuringScan, rehydrateAssetsWithWal, rememberFolder],
  );

  // ── 桌面启动时自动拉取最近目录（记住上次工作目录）+ 真实后台批处理队列 ──
  useEffect(() => {
    if (!albaBridge.isDesktop() || startupRecentLoadedRef.current) return;
    startupRecentLoadedRef.current = true;

    void albaBridge.listRecentFolders().then((res) => {
      if (res.ok && res.data.folders.length > 0) {
        setRecentFolders((prev) => {
          const merged = [...res.data.folders, ...prev.filter((x) => !res.data.folders.includes(x))].slice(0, 8);
          try {
            localStorage.setItem(RECENT_FOLDERS_STORAGE_KEY, JSON.stringify(merged));
          } catch {
            // 忽略
          }
          return merged;
        });
        void handleScanRawFolder(res.data.folders[0], { silent: true });
      } else if (recentFolders.length > 0) {
        void handleScanRawFolder(recentFolders[0], { silent: true });
      }
    });

    void albaBridge
      .listBatchJobs()
      .then((jobs) => setBatchJobs(jobs.map(mapBatchJobDto)))
      .catch(() => {
        // 首次启动无任务
      });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // ── 后台 AI 批处理队列真实定时轮询（含 cancelling 取消中过渡态） ──
  useEffect(() => {
    if (!albaBridge.isDesktop()) return;
    const hasActiveJob = batchJobs.some(
      (j) => j.status === "running" || j.status === "queued" || j.status === "cancelling",
    );
    if (!hasActiveJob && !(aiDrawerOpen && llmConfig.workMode === "headless_batch")) return;

    const timer = window.setInterval(() => {
      void albaBridge
        .listBatchJobs()
        .then((jobs) => setBatchJobs(jobs.map(mapBatchJobDto)))
        .catch(() => {
          // 忽略偶发轮询超时
        });
    }, 3000);
    return () => window.clearInterval(timer);
  }, [aiDrawerOpen, batchJobs, llmConfig.workMode]);

  // ── 手机端灵感 & 沙发审片自动轮询消费（R2-02 精确匹配 + R2-03 修订号 ACK） ──
  useEffect(() => {
    if (!albaBridge.isDesktop()) return;
    let cancelled = false;
    const pollSync = async () => {
      try {
        const st = await albaBridge.syncGetStatus();
        if (cancelled || !st.running) return;

        const [inspRes, revRes] = await Promise.all([
          albaBridge.syncListPendingInspirations(),
          albaBridge.syncListPendingReviews(),
        ]);
        if (cancelled) return;

        if (inspRes.ok && Array.isArray(inspRes.data)) {
          setPendingInspirations(inspRes.data);
        }

        if (revRes.ok && Array.isArray(revRes.data) && revRes.data.length > 0) {
          const reviews = revRes.data;
          const curPhotos = photosRef.current;
          const matchedReviews: Array<{ review: (typeof reviews)[number]; targetPhotoId: string }> = [];

          for (const rv of reviews) {
            let candidates: PhotoAsset[] = [];
            // 严格优先匹配唯一 asset_id；绝不允许裸同名文件绕过 asset_id 误伤不同目录同名照片！
            if (rv.asset_id && rv.asset_id.trim().length > 0) {
              candidates = curPhotos.filter((p) => p.id === rv.asset_id);
            } else if (rv.file_path && rv.file_path.trim().length > 0) {
              const normTarget = normalizeAssetPathKey(rv.file_path);
              candidates = curPhotos.filter(
                (p) => p.filePath && normalizeAssetPathKey(p.filePath) === normTarget,
              );
            }
            // 不唯一或尚未打开的审片保留在待处理队列，绝不误 ACK
            if (candidates.length === 1) {
              matchedReviews.push({ review: rv, targetPhotoId: candidates[0].id });
            }
          }

          if (matchedReviews.length > 0) {
            let ackedCount = 0;
            let failedCount = 0;
            const appliedMap = new Map<string, (typeof reviews)[number]>();

            for (const { review, targetPhotoId } of matchedReviews) {
              // R3-06：缺正整数 revision 时绝不发送空 ACK
              if (
                typeof review.revision !== "number" ||
                !Number.isInteger(review.revision) ||
                review.revision <= 0
              ) {
                failedCount++;
                continue;
              }
              const ackRes = await albaBridge.syncAckPendingReview(review.id, review.revision);
              if (cancelled) return;
              if (ackRes.ok && ackRes.data === true) {
                ackedCount++;
                appliedMap.set(targetPhotoId, review);
              } else {
                failedCount++;
              }
            }

            if (appliedMap.size > 0) {
              setPhotos((prev) =>
                prev.map((p) => {
                  const hit = appliedMap.get(p.id);
                  if (!hit) return p;
                  return {
                    ...p,
                    rating: typeof hit.rating === "number" ? hit.rating : p.rating,
                    flag: hit.flag ?? p.flag,
                  };
                }),
              );
              setUserTasteVotes((prev) => {
                const next = { ...prev };
                for (const [pid, hit] of appliedMap.entries()) {
                  next[pid] = {
                    rating: typeof hit.rating === "number" ? hit.rating : prev[pid]?.rating,
                    flag: hit.flag ?? prev[pid]?.flag,
                  };
                }
                return next;
              });
            }

            if (ackedCount > 0 && failedCount === 0) {
              flashToast(`已同步手机新评分与标记（${ackedCount} 条）`);
            } else if (failedCount > 0) {
              flashToast(
                `手机评分同步部分失败（成功 ${ackedCount} · 失败 ${failedCount}，失败项已保留待重试）`,
              );
            }
          }
        }
      } catch {
        // 同步服务未开或命令尚未注册时静默忽略
      }
    };

    const timer = window.setInterval(() => {
      void pollSync();
    }, 3500);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [flashToast]);

  // ── 原生导入 XMP / CUBE 预设目录（P1-08 过滤 indexed_only 空 delta，标示缺失 LUT 资源） ──
  const handleImportPresetsFolder = useCallback(async () => {
    if (!albaBridge.isDesktop()) return;
    try {
      const dir = await albaBridge.pickPresetFolder();
      if (!dir) return;
      flashToast(`正在解析预设库目录：${dir} …`);
      const res = await albaBridge.importPresetsFolder(dir);
      const importedGenes: PresetGene[] = res.presets
        .filter((p) => !p.indexed_only && Object.keys(p.delta ?? {}).length > 0)
        .map((p) => ({
          id: p.id,
          name: p.name,
          sourceKind: p.source_kind,
          warmth: p.warmth,
          contrastAxis: p.contrast_axis,
          category: p.category,
          delta: p.delta,
          indexedOnly: false,
          missingLut: Boolean(p.missing_lut || p.lut_missing || p.lut_resource_status === "missing"),
          trashedAt: null,
        }));
      if (importedGenes.length > 0) {
        setPresets((prev) => [...importedGenes, ...prev]);
      }
      const extraDetail =
        typeof res.indexed_only === "number" || typeof res.failed === "number"
          ? `（已过滤仅索引 ${res.indexed_only ?? 0} · 失败 ${res.failed ?? 0}）`
          : "";
      flashToast(`预设库导入完成：可套用 ${importedGenes.length} 条${extraDetail}`);
    } catch (err) {
      flashToast(`导入预设目录失败：${String(err)}`);
    }
  }, [flashToast]);

  // ── 拖放或原生文件对话框载入真实 RAW 路径 ──
  const handleOpenRawPaths = useCallback(
    async (paths: string[]) => {
      if (!albaBridge.isDesktop() || paths.length === 0) return;
      flushPendingEditsAndWal();
      const scanStart = captureScanStartVersions();
      flashToast(`正在读取 ${paths.length} 个本地路径中的照片…`);
      try {
        const rawScanned = await albaBridge.openRawPaths(paths);
        const { items: scanned, errors: scanErrors } = collectScanErrors(rawScanned);
        if (scanErrors.length > 0) {
          setScanErrorNotice(scanErrors);
        }
        if (scanned.length === 0) {
          flashToast("所选文件或目录中未找到支持的 RAW 原片（NEF/DNG/ARW/CR3/RAF 等）");
          return;
        }
        const label =
          paths.length === 1
            ? paths[0].split(/[\\/]/).filter(Boolean).pop() ?? "打开原片"
            : `拖入 ${scanned.length} 张原片`;
        const newAlbumId = `alb-open-${Date.now()}`;
        setAlbums((prev) => [{ id: newAlbumId, name: label, trashedAt: null }, ...prev]);

        const clock = nowClock();
        const loadedScenes: Record<string, GeneratedScene> = {};
        const restoredStepsAll: Record<string, AiWhiteboxStep[]> = {};
        const restoredBaselinesAll: Record<string, DevelopRecipe> = {};
        const restoredIndicesAll: Record<string, number> = {};
        const restoredBaseExtrasAll: Record<string, { opticalLab?: OpticalLabConfig; aiProgram?: AiProgramSpec }> = {};
        const rawAssets: PhotoAsset[] = [];

        for (const item of scanned) {
          if (item.preview_data_url) {
            try {
              loadedScenes[item.asset_id] = await loadImageUrlAsScene(item.preview_data_url);
              previewStatusRef.current.set(item.asset_id, "done");
            } catch {
              // 忽略无法直接解析的嵌入预览
            }
          }
          const { asset, restoredSteps, restoredBaselines, restoredIndices, restoredBaseExtras } =
            buildAssetFromScannedDto(item, newAlbumId, clock);
          Object.assign(restoredStepsAll, restoredSteps);
          Object.assign(restoredBaselinesAll, restoredBaselines);
          Object.assign(restoredIndicesAll, restoredIndices);
          Object.assign(restoredBaseExtrasAll, restoredBaseExtras);
          rawAssets.push(asset);
        }

        flushPendingEditsAndWal({ flushGesture: false });
        const walRehydrated = rehydrateAssetsWithWal(rawAssets);
        Object.assign(restoredStepsAll, walRehydrated.restoredSteps);
        Object.assign(restoredBaselinesAll, walRehydrated.restoredBaselines);
        Object.assign(restoredIndicesAll, walRehydrated.restoredIndices);
        Object.assign(restoredBaseExtrasAll, walRehydrated.restoredBaseExtras);
        const preserved = preserveLiveBranchesDuringScan(
          walRehydrated.assets,
          scanStart,
          walRehydrated.preferredAssetId,
          {
            restoredStepsAll,
            restoredBaselinesAll,
            restoredIndicesAll,
            restoredBaseExtrasAll,
            restoredPins: walRehydrated.restoredPins,
          },
        );
        const newAssets = preserved.assets;

        if (Object.keys(restoredBaselinesAll).length > 0) {
          const mergedBase = { ...storyBaseByBranchRef.current, ...restoredBaselinesAll };
          storyBaseByBranchRef.current = mergedBase;
          setStoryBaseByBranch(mergedBase);
        }
        if (Object.keys(restoredBaseExtrasAll).length > 0) {
          const mergedExtras = { ...storyBaseExtrasByBranchRef.current, ...restoredBaseExtrasAll };
          storyBaseExtrasByBranchRef.current = mergedExtras;
          setStoryBaseExtrasByBranch(mergedExtras);
        }
        if (Object.keys(restoredStepsAll).length > 0) {
          const mergedSteps = { ...storyStepsByBranchRef.current, ...restoredStepsAll };
          storyStepsByBranchRef.current = mergedSteps;
          setStoryStepsByBranch(mergedSteps);
          const mergedIdx = { ...storyIndexByBranchRef.current };
          for (const [k, steps] of Object.entries(restoredStepsAll)) {
            mergedIdx[k] = clampStoryboardIndex(restoredIndicesAll[k], steps.length);
          }
          storyIndexByBranchRef.current = mergedIdx;
          setStoryIndexByBranch(mergedIdx);
        }
        if (Object.keys(walRehydrated.restoredPins).length > 0) {
          const mergedPins = { ...pinsByBranchRef.current, ...walRehydrated.restoredPins };
          pinsByBranchRef.current = mergedPins;
          setPinsByBranch(mergedPins);
        }

        const incomingIds = new Set(newAssets.map((a) => a.id));
        const incomingPaths = new Set(
          newAssets.map((a) => normalizeAssetPathKey(a.filePath)).filter(Boolean),
        );
        const replacedOldIds = photosRef.current
          .filter(
            (p) =>
              !incomingIds.has(p.id) &&
              p.filePath &&
              incomingPaths.has(normalizeAssetPathKey(p.filePath)),
          )
          .map((p) => p.id);
        const dropIdSet = new Set(replacedOldIds);
        setCustomScenes((prev) =>
          mergeCustomScenesWithLru(prev, loadedScenes, { dropIds: replacedOldIds }),
        );
        const nextPhotos = [
          ...newAssets,
          ...photosRef.current.filter((p) => !incomingIds.has(p.id) && !dropIdSet.has(p.id)),
        ];
        photosRef.current = nextPhotos;
        const nextActivePhotoId = preserved.preferredAssetId ?? newAssets[0].id;
        activePhotoIdRef.current = nextActivePhotoId;
        const nextActivePhoto =
          nextPhotos.find((p) => p.id === nextActivePhotoId) ?? nextPhotos[0];
        if (nextActivePhoto) {
          activePhotoRef.current = nextActivePhoto;
          const nextActiveBranch =
            nextActivePhoto.branches.find((b) => b.id === nextActivePhoto.activeBranchId) ??
            nextActivePhoto.branches[0];
          if (nextActiveBranch) {
            activeBranchRef.current = nextActiveBranch;
            activeRecipeRef.current = nextActiveBranch.recipe;
            activeBranchKeyRef.current = `${nextActivePhoto.id}::${nextActiveBranch.id}`;
          }
        }
        setPhotos(nextPhotos);
        setActiveAlbumId(newAlbumId);
        setActivePhotoId(nextActivePhotoId);
        setViewMode(newAssets.length === 1 || preserved.preferredAssetId ? "darkroom" : "gallery");
        if (walRehydrated.restoredCount > 0) {
          flashToast(`已恢复未保存编辑：${walRehydrated.restoredSummary}`);
        } else {
          flashToast(`已载入 ${newAssets.length} 张照片（原片只读保护）`);
        }
      } catch (err) {
        flashToast(`载入原片失败：${String(err)}`);
      }
    },
    [captureScanStartVersions, flashToast, flushPendingEditsAndWal, preserveLiveBranchesDuringScan, rehydrateAssetsWithWal],
  );

  // ── 桌面原生 OS 拖放 RAW 文件/文件夹监听 ──
  useEffect(() => {
    if (!albaBridge.isDesktop()) return;
    let unlisten: (() => void) | null = null;
    let active = true;
    void (async () => {
      try {
        const { getCurrentWebview } = await import("@tauri-apps/api/webview");
        const fn = await getCurrentWebview().onDragDropEvent((event) => {
          if (!active) return;
          if (event.payload.type === "drop" && event.payload.paths.length > 0) {
            void handleOpenRawPaths(event.payload.paths);
          }
        });
        if (active) {
          unlisten = fn;
        } else {
          fn();
        }
      } catch {
        // 非桌面运行环境忽略
      }
    })();
    return () => {
      active = false;
      if (unlisten) unlisten();
    };
  }, [handleOpenRawPaths]);

  // ── 导入本机真实照片 ──
  const handleImportLocalImage = async (file: File) => {
    flushPendingEditsAndWal();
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
            label: "原片直出",
            author: "human",
            createdAt: nowClock(),
            recipe: cloneDefaultRecipe(),
          },
        ],
      };
      setCustomScenes((prev) => mergeCustomScenesWithLru(prev, { [id]: loaded }));
      setPhotos((prev) => [newAsset, ...prev]);
      setActivePhotoId(id);
      setViewMode("darkroom");
      flashToast(`已导入图片：${file.name}`);
    } catch {
      flashToast("无法打开该图片，请使用 JPEG / PNG / WebP 格式");
    }
  };

  // ── 图库多选计算摄影（HDR 包围合成 / 全景接片 / 堆栈降噪） ──
  const handleComputationalAction = async (kind: "hdr" | "pano" | "stack") => {
    const chosen = photos.filter((p) => selectedGalleryIds.includes(p.id) && !p.trashedAt);
    if (chosen.length < 2) {
      flashToast("请先勾选至少 2 张照片进行多图合成");
      return;
    }
    const labelMap = {
      hdr: "HDR 包围合成",
      pano: "全景接片",
      stack: "多帧堆栈降噪",
    };
    const paths = chosen.map((p) => p.filePath).filter((x): x is string => Boolean(x));

    if (albaBridge.isDesktop() && paths.length >= 2) {
      flashToast(`正在执行 ${labelMap[kind]}（${paths.length} 张照片）…`);
      try {
        const res =
          kind === "hdr"
            ? await albaBridge.mergeHdr(paths)
            : kind === "pano"
              ? await albaBridge.stitchPanorama(paths)
              : await albaBridge.stackDenoise(paths);
        flashToast(`${labelMap[kind]}完成（${res.elapsed_ms.toFixed(0)} ms）→ ${res.output_path}`);
        setSelectedGalleryIds([]);
      } catch (err) {
        flashToast(`${labelMap[kind]}失败：${String(err)}`);
      }
      return;
    }

    // 浏览器预览模式：清晰提示并自动为首张勾选片派生对应计算摄影分支，便于即刻体验效果
    const lead = chosen[0];
    const presetBranchRecipe = cloneDefaultRecipe();
    if (kind === "hdr") {
      presetBranchRecipe.highlights = -62;
      presetBranchRecipe.shadows = 58;
      presetBranchRecipe.detail.clarity = 22;
      presetBranchRecipe.toneMapper = "agx";
    } else if (kind === "pano") {
      presetBranchRecipe.geometry.aspectRatio = "2.39:1";
      presetBranchRecipe.geometry.crop = { x: 0, y: 0.18, w: 1, h: 0.64 };
      presetBranchRecipe.detail.dehaze = 14;
    } else {
      presetBranchRecipe.detail.denoiseLuma = 48;
      presetBranchRecipe.detail.denoiseColor = 42;
      presetBranchRecipe.detail.sharpening = 28;
    }

    const newBranchId = `br-comp-${kind}-${Date.now()}`;
    setPhotos((ps) =>
      ps.map((p) =>
        p.id === lead.id
          ? {
              ...p,
              activeBranchId: newBranchId,
              branches: [
                ...p.branches,
                {
                  id: newBranchId,
                  parentId: p.activeBranchId,
                  label: `${labelMap[kind]}预览 (${chosen.length}张)`,
                  author: "preset",
                  createdAt: nowClock(),
                  recipe: presetBranchRecipe,
                },
              ],
            }
          : p,
      ),
    );
    setActivePhotoId(lead.id);
    setViewMode("darkroom");
    setSelectedGalleryIds([]);
    flashToast(
      `网页预览模式已生成「${labelMap[kind]}」模拟版本（在桌面端打开真实照片后将执行高精度合成）`,
    );
  };

  // ── 完整无损动态故事线 & 分镜回放器联动（按 assetId::branchId 独立隔离，绝不重写丢曲线/裁切/蒙版） ──
  const getBranchStoryBase = useCallback(
    (branchKey: string) => storyBaseByBranch[branchKey] ?? cloneDefaultRecipe(),
    [storyBaseByBranch],
  );

  const applyStepsToActiveRecipe = useCallback(
    (nextSteps: AiWhiteboxStep[], stepLimit?: number, pushUndo = true) => {
      const curPhoto = activePhotoRef.current;
      const curBranch = activeBranchRef.current;
      const key = `${curPhoto.id}::${curBranch.id}`;
      const base = getBranchStoryBase(key);
      const effectiveLimit = clampStoryboardIndex(stepLimit, nextSteps.length);
      if (pushUndo) {
        const fullBefore = captureBranchSnapshot(key, curBranch);
        setUndoStacksByBranch((prev) => ({
          ...prev,
          [key]: [...(prev[key] ?? []).slice(-49), fullBefore],
        }));
        setRedoStacksByBranch((prev) => ({ ...prev, [key]: [] }));
      }
      setStoryStepsByBranch((prev) => ({ ...prev, [key]: nextSteps }));
      setStoryIndexByBranch((prev) => ({ ...prev, [key]: effectiveLimit }));
      const baseExtras = storyBaseExtrasByBranchRef.current[key] ?? {
        opticalLab: curBranch.baselineOpticalLab,
        aiProgram: curBranch.baselineAiProgram,
      };
      const synth = synthesizeStoryboardRecipe(base, nextSteps, effectiveLimit, {
        opticalLab: baseExtras?.opticalLab,
        aiProgram: baseExtras?.aiProgram,
      });
      commitRecipe(() => synth.recipe, false);
      if (synth.hasOpticalSteps || synth.hasAiProgramSteps) {
        setBranchExtraLayers(curPhoto.id, curBranch.id, {
          setOptical: synth.hasOpticalSteps,
          opticalLab: synth.opticalLab,
          setAiProgram: synth.hasAiProgramSteps,
          aiProgram: synth.aiProgram,
        });
      }
    },
    [captureBranchSnapshot, commitRecipe, getBranchStoryBase, setBranchExtraLayers],
  );

  const handleStoryboardIndexChange = useCallback(
    (stepIdx: number) => {
      const curPhoto = activePhotoRef.current;
      const curBranch = activeBranchRef.current;
      const key = `${curPhoto.id}::${curBranch.id}`;
      const steps = storyStepsByBranchRef.current[key] ?? [];
      const clamped = Math.max(0, Math.min(steps.length, stepIdx));
      const base = getBranchStoryBase(key);
      setStoryIndexByBranch((prev) => ({ ...prev, [key]: clamped }));
      const baseExtras = storyBaseExtrasByBranchRef.current[key] ?? {
        opticalLab: curBranch.baselineOpticalLab,
        aiProgram: curBranch.baselineAiProgram,
      };
      const synth = synthesizeStoryboardRecipe(base, steps, clamped, {
        opticalLab: baseExtras?.opticalLab,
        aiProgram: baseExtras?.aiProgram,
      });
      commitRecipe(() => synth.recipe, false);
      if (synth.hasOpticalSteps || synth.hasAiProgramSteps) {
        setBranchExtraLayers(curPhoto.id, curBranch.id, {
          setOptical: synth.hasOpticalSteps,
          opticalLab: synth.opticalLab,
          setAiProgram: synth.hasAiProgramSteps,
          aiProgram: synth.aiProgram,
        });
      }
    },
    [commitRecipe, getBranchStoryBase, setBranchExtraLayers],
  );

  const handleForkBranch = useCallback(
    (
      label: string,
      customRecipe?: DevelopRecipe,
      author: RecipeBranch["author"] = "human",
      extra?: {
        targetPhotoId?: string;
        parentBranchId?: string;
        opticalLab?: OpticalLabConfig;
        aiProgram?: AiProgramSpec;
        initialSteps?: AiWhiteboxStep[];
        baselineRecipe?: DevelopRecipe;
        stepReason?: string;
        activate?: boolean;
      },
    ) => {
      const curPhoto = activePhotoRef.current;
      const curBranch = activeBranchRef.current;
      const targetPhotoId = extra?.targetPhotoId ?? curPhoto.id;
      const targetPhoto = photosRef.current.find((p) => p.id === targetPhotoId) ?? curPhoto;
      const parentId = extra?.parentBranchId ?? (targetPhotoId === curPhoto.id ? curBranch.id : targetPhoto.activeBranchId);
      // P1-01：跨图/延迟候选分支严格从原目标父分支快照继承，绝不误读当前已切走的其他分支！
      const sourceBranch =
        targetPhoto.branches.find((b) => b.id === parentId) ??
        (targetPhotoId === curPhoto.id ? curBranch : targetPhoto.branches[0]);
      const branchId = `br-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
      const beforeRecipe = deepCloneRecipe(sourceBranch.recipe);
      const nextRecipe = customRecipe ? normalizeRecipe(customRecipe) : deepCloneRecipe(sourceBranch.recipe);
      const nextOptical = extra?.opticalLab !== undefined
        ? normalizeOpticalLab(extra.opticalLab)
        : sourceBranch.opticalLab
          ? normalizeOpticalLab(sourceBranch.opticalLab)
          : undefined;
      const nextAiProg =
        extra?.aiProgram !== undefined
          ? extra.aiProgram
          : sourceBranch.aiProgram
            ? JSON.parse(JSON.stringify(sourceBranch.aiProgram))
            : undefined;

      const newBranch: RecipeBranch = {
        id: branchId,
        parentId,
        label,
        author,
        modelName:
          author === "ai_system2"
            ? llmConfig.roleSlots.find((s) => s.slotId === llmConfig.activeSlotId)?.model
            : undefined,
        createdAt: nowClock(),
        recipe: nextRecipe,
        opticalLab: nextOptical,
        aiProgram: nextAiProg,
      };
      const newKey = `${targetPhotoId}::${branchId}`;
      const activate = extra?.activate !== false;

      if (activate) {
        flushPendingEditsAndWal();
      }
      bumpBranchDirtyAndRevision(targetPhoto, branchId);
      setBakedPreview(null);
      const updatedPhotos = photosRef.current.map((p) =>
        p.id === targetPhotoId
          ? {
              ...p,
              activeBranchId: activate ? branchId : p.activeBranchId,
              branches: [...p.branches, newBranch],
            }
          : p,
      );
      photosRef.current = updatedPhotos;
      const updatedTargetPhoto =
        updatedPhotos.find((p) => p.id === targetPhotoId) ?? targetPhoto;
      if (activate && targetPhotoId === activePhotoRef.current.id) {
        activePhotoRef.current = updatedTargetPhoto;
        activeBranchRef.current = newBranch;
        activeRecipeRef.current = nextRecipe;
        activeBranchKeyRef.current = newKey;
      }
      setPhotos(updatedPhotos);

      let forkBase: DevelopRecipe = beforeRecipe;
      let forkSteps: AiWhiteboxStep[] = [];
      let forkIndex = 0;

      if (extra?.initialSteps && extra.initialSteps.length > 0) {
        forkBase = extra.baselineRecipe
          ? deepCloneRecipe(extra.baselineRecipe)
          : extra.initialSteps[0]?.baseSnapshot
            ? deepCloneRecipe(extra.initialSteps[0].baseSnapshot)
            : cloneDefaultRecipe();
        forkSteps = extra.initialSteps;
        forkIndex = extra.initialSteps.length;
      } else if (customRecipe) {
        forkBase = extra?.baselineRecipe
          ? deepCloneRecipe(extra.baselineRecipe)
          : cloneDefaultRecipe();
        const diffStep = buildDiffStoryboardStep(forkBase, nextRecipe, {
          label,
          reason: extra?.stepReason,
          author: author === "ai_system2" ? "ai" : author === "mobile" ? "mobile" : author === "preset" ? "preset" : "human",
          timestamp: nowClock(),
          opticalLabSnapshot: nextOptical,
          aiProgramSnapshot: nextAiProg,
        });
        if (diffStep) {
          forkSteps = [diffStep];
          forkIndex = 1;
        }
      }

      const nextBaseMap = { ...storyBaseByBranchRef.current, [newKey]: forkBase };
      storyBaseByBranchRef.current = nextBaseMap;
      setStoryBaseByBranch(nextBaseMap);
      const nextStepsMap = { ...storyStepsByBranchRef.current, [newKey]: forkSteps };
      storyStepsByBranchRef.current = nextStepsMap;
      setStoryStepsByBranch(nextStepsMap);
      const nextIdxMap = { ...storyIndexByBranchRef.current, [newKey]: forkIndex };
      storyIndexByBranchRef.current = nextIdxMap;
      setStoryIndexByBranch(nextIdxMap);

      if (!activate) {
        flushBranchWalNow(updatedTargetPhoto, newBranch, {
          forceWrite: true,
          updateLastActive: false,
          overrideStoryboard: { base: forkBase, steps: forkSteps, index: forkIndex },
        });
      }

      flashToast(`已创建修图版本：${label}`);
      return branchId;
    },
    [bumpBranchDirtyAndRevision, flashToast, flushBranchWalNow, flushPendingEditsAndWal, llmConfig],
  );

  const handleForkAtStoryboardStep = useCallback(
    (stepIdx: number) => {
      const key = activeBranchKeyRef.current;
      const steps = storyStepsByBranchRef.current[key] ?? [];
      const clamped = Math.max(0, Math.min(steps.length, stepIdx));
      const base = getBranchStoryBase(key);
      const curBranch = activeBranchRef.current;
      const baseExtras = storyBaseExtrasByBranchRef.current[key] ?? {
        opticalLab: curBranch.baselineOpticalLab,
        aiProgram: curBranch.baselineAiProgram,
      };
      const synth = synthesizeStoryboardRecipe(base, steps, clamped, {
        opticalLab: baseExtras?.opticalLab,
        aiProgram: baseExtras?.aiProgram,
      });
      const stepName = clamped === 0 ? "原片" : steps[clamped - 1]?.label ?? `Step ${clamped}`;
      handleForkBranch(`第 ${clamped} 步 · ${stepName}`, synth.recipe, "ai_system2", {
        opticalLab: synth.opticalLab,
        aiProgram: synth.aiProgram,
        baselineRecipe: base,
        initialSteps: steps.slice(0, clamped),
      });
    },
    [getBranchStoryBase, handleForkBranch],
  );

  const handleGenerateCodexImage = useCallback(
    async (opts: {
      prompt: string;
      model?: string;
      aspectRatio: string;
      superFuseWithOriginal: boolean;
    }) => {
      const prompt = opts.prompt.trim();
      if (!prompt) return;
      const reqPhoto = activePhotoRef.current;
      const reqBranch = activeBranchRef.current;
      const reqPhotoId = reqPhoto.id;
      const reqBranchKey = `${reqPhotoId}::${reqBranch.id}`;
      const reqPins = (pinsByBranchRef.current[reqBranchKey] ?? []).filter((p) => p.enabled);
      const pinNotes = reqPins.map(
        (p) =>
          `#${p.index}「${p.note || "目标区域"}」(横 ${Math.round(p.x * 100)}%，纵 ${Math.round(p.y * 100)}%，范围 ${Math.round(p.radius * 100)}%)`,
      );
      const slot =
        llmConfig.roleSlots.find((s) => s.slotId === llmConfig.activeSlotId) ??
        llmConfig.roleSlots[0];
      const model = opts.model?.trim() || "";
      if (!model || !isAllowedCodexImageModelName(model)) {
        flashToast("当前未检测到支持生图的 Codex GPT 模型，请检查本机 Codex 配置");
        return;
      }

      const userMsg: AiChatEntry = {
        id: `u-img-${Date.now()}`,
        role: "user",
        timestamp: nowClock(),
        content:
          pinNotes.length > 0
            ? `[GPT 创意重绘] ${prompt}\n画面标点：${pinNotes.join("；")}`
            : `[GPT 创意重绘] ${prompt}`,
      };
      appendChatEntry(reqPhotoId, [userMsg]);

      if (!albaBridge.isDesktop()) {
        appendChatEntry(reqPhotoId, [
          {
            id: `a-img-web-${Date.now()}`,
            role: "assistant",
            modelLabel: "Codex GPT 创意重绘",
            timestamp: nowClock(),
            content: "当前为网页预览模式，请在桌面端 Alba 中安装并登录 Codex 工具后使用创意重绘。",
          },
        ]);
        return;
      }

      setGeneratingCodexImage(true);
      flashToast(`正在调用 Codex（${model}）生成创意重绘…`);
      try {
        const res = await albaBridge.runCodexImageGenerate({
          filePath: reqPhoto.filePath,
          recipe: deepCloneRecipe(reqBranch.recipe),
          prompt,
          model,
          thinking: slot.thinking,
          aspectRatio: opts.aspectRatio === "original" ? undefined : opts.aspectRatio,
          pinNotes: pinNotes.length > 0 ? pinNotes : undefined,
          superFuseWithOriginal: opts.superFuseWithOriginal,
        });
        appendChatEntry(reqPhotoId, [
          {
            id: `a-img-${Date.now()}`,
            role: "assistant",
            modelLabel: `Codex · ${res.model_used}`,
            timestamp: nowClock(),
            content:
              res.assistant_note ||
              (res.fused_with_original
                ? "已完成创意重绘，并自动保留原片超清细节。"
                : "已完成创意重绘。"),
            generatedImage: {
              generatedPath: res.generated_path,
              finalPath: res.final_path,
              fusedWithOriginal: res.fused_with_original,
              generatedWidth: res.generated_width,
              generatedHeight: res.generated_height,
              finalWidth: res.final_width,
              finalHeight: res.final_height,
              previewDataUrl: res.preview_data_url,
              rawGeneratedPreviewDataUrl: res.raw_generated_preview_data_url,
              modelUsed: res.model_used,
              elapsedMs: res.elapsed_ms,
            },
          },
        ]);
        flashToast(
          res.fused_with_original
            ? `创意重绘完成并已融合原片超清细节（${Math.round(res.elapsed_ms)} ms）`
            : `创意重绘完成（${Math.round(res.elapsed_ms)} ms）`,
        );
      } catch (err) {
        const msg = String(err);
        appendChatEntry(reqPhotoId, [
          {
            id: `a-img-err-${Date.now()}`,
            role: "assistant",
            modelLabel: "Codex GPT 创意重绘",
            timestamp: nowClock(),
            content: `生成失败：${msg}`,
          },
        ]);
        flashToast(`创意重绘失败：${msg}`);
      } finally {
        setGeneratingCodexImage(false);
      }
    },
    [appendChatEntry, flashToast, llmConfig],
  );

  const handleSendAiPrompt = useCallback(
    async (rawPrompt: string) => {
      const slot =
        llmConfig.roleSlots.find((s) => s.slotId === llmConfig.activeSlotId) ??
        llmConfig.roleSlots[0];
      // 冻结请求发起时的 (assetId, branchId, branchKey, baseRecipe, requestBaseRevision) 防止切图/切分支/并行手改串写！
      const reqPhotoId = activePhoto.id;
      const reqFilename = activePhoto.filename;
      const reqFilePath = activePhoto.filePath;
      const reqBranchId = activeBranch.id;
      const reqBranchKey = `${reqPhotoId}::${reqBranchId}`;
      const reqBaseRecipe = deepCloneRecipe(activeBranch.recipe);
      const reqBaseOpticalLab = activeBranch.opticalLab
        ? normalizeOpticalLab(activeBranch.opticalLab)
        : undefined;
      const reqBaseAiProgram = activeBranch.aiProgram
        ? (JSON.parse(JSON.stringify(activeBranch.aiProgram)) as AiProgramSpec)
        : undefined;
      const requestBaseRevision = branchRevisionByKeyRef.current[reqBranchKey] ?? 0;
      const reqPins = (pinsByBranch[reqBranchKey] ?? []).filter((p) => p.enabled);

      const pinContext =
        reqPins.length > 0
          ? `[画面标点参考] ${reqPins
              .map(
                (p) =>
                  `#${p.index}「${p.note || "目标区域"}」(${p.x.toFixed(2)}, ${p.y.toFixed(2)}, r=${Math.round(p.radius * 100)}%)`,
              )
              .join("；")}\n`
          : "";
      const promptWithPins = `${pinContext}${rawPrompt}`;

      const userMsg: AiChatEntry = {
        id: `u-${Date.now()}`,
        role: "user",
        timestamp: nowClock(),
        content: pinContext ? `${rawPrompt}\n${pinContext.trim()}` : rawPrompt,
      };

      if (albaBridge.isDesktop() && reqFilePath) {
        appendChatEntry(reqPhotoId, [userMsg]);
        flashToast(`正在调用 ${slot.model} 看图并调修 ${reqFilename} …`);
        try {
          const normalizedConfig: LlmCollaboratorConfig = {
            ...llmConfig,
            executorModel: llmConfig.executorModel || INITIAL_LLM_CONFIG.executorModel,
          };
          const res = await albaBridge.runAiEdit(
            reqFilePath,
            promptWithPins,
            reqBaseRecipe,
            normalizedConfig,
          );

          const finalRecipe = res.updated_recipe
            ? normalizeRecipe(res.updated_recipe)
            : reqBaseRecipe;

          // 把后端返回的真实 steps 逐条转换为动态白盒步骤；若旧后端仅返回最终配方，自动按 before->after 算真差值！
          const executedSteps: AiWhiteboxStep[] = [];
          if (Array.isArray(res.steps) && res.steps.length > 0) {
            let rollingBase = deepCloneRecipe(reqBaseRecipe);
            for (const s of res.steps) {
              const snap = s.recipe_snapshot
                ? normalizeRecipe(s.recipe_snapshot)
                : s.delta
                  ? normalizeRecipe({ ...rollingBase, ...s.delta })
                  : rollingBase;
              executedSteps.push({
                id: s.id || `ai-step-${Date.now()}-${Math.random().toString(36).slice(2, 5)}`,
                label: s.label || s.tool_name || "AI 工具步骤",
                reason: s.rationale || `${res.model_used} 执行调修`,
                enabled: true,
                strength: 100,
                author: s.author ?? "ai",
                modelName: res.model_used,
                toolName: s.tool_name,
                timestamp: nowClock(),
                delta: s.delta ?? {},
                baseSnapshot: rollingBase,
                snapshot: snap,
              });
              rollingBase = snap;
            }
          } else if (res.updated_recipe) {
            const diffStep = buildDiffStoryboardStep(reqBaseRecipe, finalRecipe, {
              label: `AI 调修 · ${rawPrompt.slice(0, 14)}`,
              reason: `${res.model_used}：${res.reply.slice(0, 96)}`,
              author: "ai",
              modelName: res.model_used,
              timestamp: nowClock(),
            });
            if (diffStep) executedSteps.push(diffStep);
          }

          if (res.updated_recipe) {
            const branchChanged = activeBranchKeyRef.current !== reqBranchKey;
            const currentRevision = branchRevisionByKeyRef.current[reqBranchKey] ?? 0;
            const revisionMoved = currentRevision !== requestBaseRevision;
            // 若用户已切换了照片/分支，或在 AI 返回前对同一分支做了新的手动修改，另存为非破坏性候选分支，绝不覆盖用户手改！
            if (branchChanged || revisionMoved) {
              handleForkBranch(`AI 候选 · ${rawPrompt.slice(0, 12)}`, finalRecipe, "ai_system2", {
                targetPhotoId: reqPhotoId,
                parentBranchId: reqBranchId,
                opticalLab: reqBaseOpticalLab,
                aiProgram: reqBaseAiProgram,
                baselineRecipe: reqBaseRecipe,
                initialSteps: executedSteps,
                activate: false,
              });
              flashToast(
                revisionMoved && !branchChanged
                  ? "检测到 AI 返回期间有新的手动修改，AI 方案已另存为新版本（未覆盖手改）"
                  : `原照片 ${reqFilename} 的 AI 方案已另存为新版本（未覆盖当前编辑）`,
              );
            } else {
              commitRecipe(() => finalRecipe, true);
              if (executedSteps.length > 0) {
                appendStoryboardSteps(reqBranchKey, reqBaseRecipe, executedSteps);
              }
            }
          }

          const botMsg: AiChatEntry = {
            id: `a-${Date.now() + 1}`,
            role: "assistant",
            modelLabel: `${res.model_used}`,
            timestamp: nowClock(),
            content: res.reply,
            appliedSteps: executedSteps.length || res.steps_applied,
          };
          appendChatEntry(reqPhotoId, [botMsg]);
          flashToast(`AI 调修完成（${res.elapsed_ms} ms，记录 ${executedSteps.length || res.steps_applied} 步）`);
          return;
        } catch (err) {
          const errMsg: AiChatEntry = {
            id: `a-${Date.now() + 1}`,
            role: "assistant",
            modelLabel: `${slot.model} · 报错`,
            timestamp: nowClock(),
            content: `调用 AI 助手失败：${String(err)}`,
          };
          appendChatEntry(reqPhotoId, [errMsg]);
          return;
        }
      }

      // 演示合成图 / 浏览器预览模式：基于当前配方增量动态追加真实步骤（绝不抹掉现有曲线/裁切/蒙版！）
      const lower = rawPrompt.toLowerCase();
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
            author: "ai",
            modelName: slot.model,
            delta: { contrast: 40, blacks: -18, highlights: -24, toneMapper: "agx" },
          },
          {
            id: `s-${Date.now()}-2`,
            label: "银盐黑白风格滤镜",
            reason: "饱和度归零并叠加 85% 银盐黑白滤镜",
            enabled: true,
            strength: 90,
            author: "ai",
            modelName: slot.model,
            delta: { saturation: -100, lutId: "leica-mono", lutStrength: 85 },
          },
        ];
        replyText = "已按银盐黑白思路生成新版本并记录 2 条修图步骤。";
        const synth = synthesizeStoryboardRecipe(reqBaseRecipe, newSteps);
        handleForkBranch("AI 银盐黑白对比", synth.recipe, "ai_system2", {
          initialSteps: newSteps,
        });
        appendChatEntry(reqPhotoId, [
          userMsg,
          {
            id: `a-${Date.now() + 1}`,
            role: "assistant",
            modelLabel: `${slot.model} · 演示推演`,
            timestamp: nowClock(),
            content: replyText,
            appliedSteps: newSteps.length,
          },
        ]);
        return;
      } else if (lower.includes("胶片") || lower.includes("2383") || lower.includes("电影")) {
        newSteps = [
          {
            id: `s-${Date.now()}-1`,
            label: "电影胶片反差与高光过渡",
            reason: "切换电影质感（浓郁），高光 -30、阴影 +16、对比度 +24",
            enabled: true,
            strength: 100,
            author: "ai",
            modelName: slot.model,
            delta: { contrast: 24, highlights: -30, shadows: 16, toneMapper: "filmic" },
          },
          {
            id: `s-${Date.now()}-2`,
            label: "经典电影青橙滤镜",
            reason: "色温 +12 并叠加 72% 经典电影印片滤镜",
            enabled: true,
            strength: 100,
            author: "ai",
            modelName: slot.model,
            delta: { tempOffset: 12, vibrance: 14, lutId: "kodak-2383", lutStrength: 72 },
          },
        ];
        replyText = `已按「${rawPrompt}」生成 2 条胶片修图步骤并添加到 ${reqFilename}。`;
      } else if (lower.includes("蓝调") || lower.includes("冷")) {
        newSteps = [
          {
            id: `s-${Date.now()}-1`,
            label: "冷青大气白平衡",
            reason: "相对色温 -30、色调 -6，强化蓝调冷清通透感",
            enabled: true,
            strength: 100,
            author: "ai",
            modelName: slot.model,
            delta: { tempOffset: -30, tintOffset: -6, exposureEv: 0.1 },
          },
          {
            id: `s-${Date.now()}-2`,
            label: "暗部细节保护与均衡反差",
            reason: "阴影 +42、黑色色阶 +8、高光 -28，保护暗部细节",
            enabled: true,
            strength: 100,
            author: "ai",
            modelName: slot.model,
            delta: { shadows: 42, blacks: 8, highlights: -28, toneMapper: "sigmoid" },
          },
        ];
        replyText = `已完成 ${reqFilename} 的蓝调冷清调色，可按住 \\ 随时查看原图对比。`;
      } else {
        newSteps = [
          {
            id: `s-${Date.now()}-1`,
            label: "高光保护与明暗均衡",
            reason: "切换自然高光（柔和），配合高光 -38、阴影 +28、曝光 +0.18 EV",
            enabled: true,
            strength: 100,
            author: "ai",
            modelName: slot.model,
            delta: { highlights: -38, shadows: 28, exposureEv: 0.18, toneMapper: "agx" },
          },
          {
            id: `s-${Date.now()}-2`,
            label: "色彩通透与氛围微调",
            reason: "对比度 +14、色温 +12、自然饱和度 +20",
            enabled: true,
            strength: 95,
            author: "ai",
            modelName: slot.model,
            delta: { contrast: 14, tempOffset: 12, vibrance: 20 },
          },
        ];
        replyText = `已按「${rawPrompt}」为 ${reqFilename} 添加 2 条修图步骤（桌面端打开本机照片后将直连 AI 看图调色）。`;
      }

      if (reqPins.length > 0) {
        const pinMasks: LocalMaskLayer[] = reqPins.slice(0, 4).map((pin) => {
          const isDarken = rawPrompt.includes("压") || rawPrompt.includes("暗");
          const isWarm = rawPrompt.includes("暖") || rawPrompt.includes("金");
          const isCool = rawPrompt.includes("冷") || rawPrompt.includes("蓝");
          return {
            id: `pin-mask-${pin.id}-${Date.now()}`,
            name: `AI 标点 #${pin.index} · ${pin.note || "局部"}`,
            kind: "radial",
            enabled: true,
            invert: false,
            opacity: 85,
            x1: 0.5,
            y1: 0,
            x2: 0.5,
            y2: 0.5,
            cx: pin.x,
            cy: pin.y,
            rx: pin.radius,
            ry: pin.radius,
            angleDeg: 0,
            feather: 68,
            lumaMin: 0,
            lumaMax: 100,
            lumaFeather: 15,
            targetHue: 210,
            hueTolerance: 35,
            minSat: 20,
            colorFeather: 20,
            adjustments: {
              ...DEFAULT_MASK_ADJUSTMENTS,
              exposureEv: isDarken ? -0.45 : 0.35,
              highlights: isDarken ? -35 : 0,
              shadows: isDarken ? 0 : 28,
              tempOffset: isWarm ? 18 : isCool ? -18 : 0,
              clarity: 16,
            },
          };
        });
        newSteps.push({
          id: `s-${Date.now()}-pins`,
          label: `AI 标点局部调整 (${reqPins.length} 处)`,
          reason: reqPins
            .map((p) => `#${p.index} ${p.note || "区域"} (范围 ${Math.round(p.radius * 100)}%)`)
            .join(" / "),
          enabled: true,
          strength: 100,
          author: "ai",
          modelName: slot.model,
          delta: { masks: pinMasks },
        });
        replyText += ` 已针对画布 ${reqPins.length} 个标点生成局部调整选区。`;
      }

      const existingSteps = storyStepsByBranch[reqBranchKey] ?? [];
      const mergedSteps = [...existingSteps, ...newSteps];
      setStoryBaseByBranch((prev) =>
        prev[reqBranchKey] ? prev : { ...prev, [reqBranchKey]: reqBaseRecipe },
      );
      applyStepsToActiveRecipe(mergedSteps, mergedSteps.length, true);
      const botMsg: AiChatEntry = {
        id: `a-${Date.now() + 1}`,
        role: "assistant",
        modelLabel: `${slot.model} · ${slot.provider}`,
        timestamp: nowClock(),
        content: replyText,
        appliedSteps: newSteps.length,
      };
      appendChatEntry(reqPhotoId, [userMsg, botMsg]);
    },
    [
      activeBranch.id,
      activeBranch.recipe,
      activePhoto.filePath,
      activePhoto.filename,
      activePhoto.id,
      appendChatEntry,
      appendStoryboardSteps,
      applyStepsToActiveRecipe,
      commitRecipe,
      flashToast,
      handleForkBranch,
      llmConfig,
      pinsByBranch,
      storyStepsByBranch,
    ],
  );

  // ── 模块“已修改”微光状态判断 ──
  const basicModified =
    Math.abs(effectiveRecipe.exposureEv) > 0.005 ||
    effectiveRecipe.contrast !== 0 ||
    effectiveRecipe.highlights !== 0 ||
    effectiveRecipe.shadows !== 0 ||
    effectiveRecipe.whites !== 0 ||
    effectiveRecipe.blacks !== 0 ||
    effectiveRecipe.tempOffset !== 0 ||
    effectiveRecipe.tintOffset !== 0;

  const curveModified = !isToneCurveIdentity(effectiveRecipe.toneCurve);

  const hslModified =
    effectiveRecipe.vibrance !== 0 ||
    effectiveRecipe.saturation !== 0 ||
    HSL_COLOR_ORDER.some((id) => {
      const c = effectiveRecipe.hsl[id];
      return c.hue !== 0 || c.sat !== 0 || c.lum !== 0;
    });

  const gradingModified =
    effectiveRecipe.colorGrading.shadows.sat > 0 ||
    effectiveRecipe.colorGrading.shadows.lum !== 0 ||
    effectiveRecipe.colorGrading.midtones.sat > 0 ||
    effectiveRecipe.colorGrading.midtones.lum !== 0 ||
    effectiveRecipe.colorGrading.highlights.sat > 0 ||
    effectiveRecipe.colorGrading.highlights.lum !== 0 ||
    effectiveRecipe.colorGrading.global.sat > 0 ||
    effectiveRecipe.colorGrading.global.lum !== 0;

  const detailModified =
    effectiveRecipe.detail.clarity !== 0 ||
    effectiveRecipe.detail.texture !== 0 ||
    effectiveRecipe.detail.dehaze !== 0 ||
    effectiveRecipe.detail.sharpening > 0 ||
    effectiveRecipe.detail.denoiseLuma > 0 ||
    effectiveRecipe.detail.denoiseColor > 0;

  const effectsModified =
    effectiveRecipe.effects.vignetteAmount !== 0 ||
    effectiveRecipe.effects.grainAmount > 0;

  const lookModified =
    effectiveRecipe.toneMapper !== "agx" ||
    (effectiveRecipe.lutId !== "none" && effectiveRecipe.lutStrength > 0);

  // ── Ctrl+K 全局命令面板条目 ──
  const paletteCommands: PaletteCommand[] = useMemo(
    () => [
      {
        id: "cmd-export-modal",
        category: "文件",
        label: "导出照片（支持 JPEG / PNG / TIFF / PSD / AVIF / OpenEXR / Ultra HDR）",
        shortcut: "Ctrl+E",
        run: () => setExportModalOpen(true),
      },
      {
        id: "cmd-workspace-instant",
        category: "工作台",
        label: "切换至「快速修图」一键出片",
        shortcut: "Alt+1",
        run: () => switchWorkspaceMode("instant"),
      },
      {
        id: "cmd-workspace-pro",
        category: "工作台",
        label: "切换至「专业调色」全功能面板",
        shortcut: "Alt+2",
        run: () => switchWorkspaceMode("pro"),
      },
      {
        id: "cmd-workspace-hyperlab",
        category: "工作台",
        label: "打开「创意工坊」（风格融合 / 胶片质感 / 光影重塑 / 批修）",
        shortcut: "Alt+3",
        run: () => switchWorkspaceMode("hyperlab"),
      },
      {
        id: "cmd-creative-studio",
        category: "工坊",
        label: "打开「拼图与多图合成」（宫格拼图 / 相框 / 多图合成 / 3D 微动）",
        run: () => {
          setCreativeInitialOp(null);
          setCreativeModalOpen(true);
        },
      },
      {
        id: "cmd-pin-ai",
        category: "修图工具",
        label: "进入 / 退出画面标点修图模式",
        shortcut: "P",
        run: () => activateTool("pin"),
      },
      {
        id: "cmd-soft-proof",
        category: "校色",
        label: `切换色彩预览（当前：${softProofAnalysis.label}）`,
        shortcut: "S",
        run: () => cycleSoftProof(),
      },
      {
        id: "cmd-crop",
        category: "修图工具",
        label: "进入 / 退出裁切与校正模式",
        shortcut: "R",
        run: () => activateTool("crop"),
      },
      {
        id: "cmd-mask",
        category: "修图工具",
        label: "打开局部调整面板",
        shortcut: "K",
        run: () => activateTool("mask"),
      },
      {
        id: "cmd-mask-overlay",
        category: "修图工具",
        label: showMaskOverlay ? "关闭选区红色叠加预览" : "开启选区红色叠加预览",
        shortcut: "O",
        run: () => setShowMaskOverlay((v) => !v),
      },
      {
        id: "cmd-spot",
        category: "修图工具",
        label: "进入 / 退出污点消除与内容修复模式",
        shortcut: "Q",
        run: () => activateTool("spot"),
      },
      {
        id: "cmd-theme",
        category: "外观",
        label: `切换深色 / 浅色界面（当前：${theme === "night" ? "深色" : "浅色"}）`,
        shortcut: "B",
        run: () => setTheme((t) => (t === "night" ? "day" : "night")),
      },
      {
        id: "cmd-darkroom",
        category: "视图",
        label: "进入调色视图",
        shortcut: "1",
        run: () => setViewMode("darkroom"),
      },
      {
        id: "cmd-split2",
        category: "视图",
        label: "进入左右对比视图",
        shortcut: "2",
        run: () => setViewMode("split2"),
      },
      {
        id: "cmd-split4",
        category: "视图",
        label: "进入四图对比视图",
        shortcut: "4",
        run: () => setViewMode("split4"),
      },
      {
        id: "cmd-gallery",
        category: "视图",
        label: "进入图库视图（支持多选 HDR / 全景 / 多帧降噪）",
        shortcut: "G",
        run: () => setViewMode("gallery"),
      },
      {
        id: "cmd-genemap",
        category: "预设",
        label: "打开预设风格库",
        shortcut: "M",
        run: () => setViewMode("genemap"),
      },
      {
        id: "cmd-ai",
        category: "AI 助手",
        label: `${aiDrawerOpen ? "收起" : "展开"} AI 修图助手`,
        shortcut: "A",
        run: () => toggleAiDrawer(),
      },
      {
        id: "cmd-ai-batch",
        category: "AI 助手",
        label: "切换至后台批量处理队列",
        run: () => {
          openAiDrawer();
          setLlmConfig((c) => ({ ...c, workMode: "headless_batch" }));
        },
      },
      {
        id: "cmd-curtain",
        category: "对比",
        label: splitCurtainX >= 0 ? "关闭对比滑帘" : "开启对比滑帘（原图 / 调色后）",
        run: () => {
          setViewMode("darkroom");
          setSplitCurtainX((x) => (x >= 0 ? -1 : 0.5));
        },
      },
      {
        id: "cmd-clip",
        category: "校色",
        label: showClipping ? "关闭高光/暗部过曝提示" : "开启高光/暗部过曝提示",
        shortcut: "J",
        run: () => setShowClipping((v) => !v),
      },
      {
        id: "cmd-reset",
        category: "调色",
        label: "重置当前照片所有调色参数",
        run: () => {
          commitRecipe(() => cloneDefaultRecipe(), true);
          flashToast("已重置当前版本全部调色参数");
        },
      },
      {
        id: "cmd-save-sidecar",
        category: "文件",
        label: "保存修图方案（自动保存到同目录修图记录，不改原片）",
        shortcut: "Ctrl+S",
        run: () => handleSaveActiveSidecar(),
      },
      {
        id: "cmd-develop-hd",
        category: "调色",
        label: "重新加载高清原片底图",
        run: () => {
          if (!albaBridge.isDesktop() || !activePhoto.filePath) {
            flashToast("当前为内置演示图；打开本机照片后可刷新高清原片底图");
            return;
          }
          const fp = activePhoto.filePath;
          const pid = activePhoto.id;
          flashToast(`正在加载高清原片底图：${activePhoto.filename} …`);
          setDarkroomBaseLoading(true);
          void albaBridge
            .loadDarkroomBase(fp, 2048)
            .then(async (res) => {
              if (!res.ok) {
                flashToast(`刷新原片底图失败：${res.error}`);
                return;
              }
              const scene = await loadDarkroomBaseAsScene(res.data);
              if (!scene) {
                flashToast("刷新原片底图失败：未返回有效图像数据");
                return;
              }
              darkroomBaseLoadedRef.current.set(pid, scene.isLinearRec2020 ? "linear16f" : "sdr");
              previewStatusRef.current.set(pid, "done");
              setCustomScenes((prev) =>
                mergeCustomScenesWithLru(prev, { [pid]: scene }, { allowDowngrade: true }),
              );
              setDarkroomBaseDcpMap((prev) => ({
                ...prev,
                [pid]: scene.isLinearRec2020
                  ? `${res.data.dcp_profile ?? "原片色彩"} · 高精度原片`
                  : (res.data.dcp_profile ?? "原片色彩"),
              }));
              flashToast(
                `原片底图已就绪（${res.data.width}×${res.data.height}${scene.isLinearRec2020 ? " · 高精度" : ""} · ${res.data.elapsed_ms.toFixed(0)} ms）`,
              );
            })
            .finally(() => setDarkroomBaseLoading(false));
        },
      },
      {
        id: "cmd-mobile-sync",
        category: "手机",
        label: "连接手机（同一 Wi-Fi 看片、发灵感与远程修图）",
        run: () => setSyncModalOpen(true),
      },
      {
        id: "cmd-feedback",
        category: "系统",
        label: "一键诊断与反馈（检查新版本与画面渲染自检）",
        run: () => setFeedbackOpen(true),
      },
    ],
    [
      activateTool,
      activeBranch.label,
      activeBranch.recipe,
      activePhoto.filePath,
      activePhoto.filename,
      activePhoto.id,
      aiDrawerOpen,
      commitRecipe,
      cycleSoftProof,
      flashToast,
      handleSaveActiveSidecar,
      showClipping,
      showMaskOverlay,
      softProofAnalysis.label,
      splitCurtainX,
      switchWorkspaceMode,
      theme,
    ],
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
      { id: "q-orig", label: "① 原图", sub: "未调整", recipe: DEFAULT_RECIPE, forceOrig: true },
      {
        id: "q-cur",
        label: "② 当前调色",
        sub: activeBranch.label,
        recipe: effectiveRecipe,
        forceOrig: false,
      },
      {
        id: "q-a",
        label: "③ 候选 A · 晨曦通透",
        sub: "自然高光 · 晨曦雪峰",
        recipe: branch2,
        forceOrig: false,
      },
      {
        id: "q-b",
        label: "④ 候选 B · 胶片电影",
        sub: "电影质感 · 经典印片",
        recipe: branch3,
        forceOrig: false,
      },
    ];
  }, [activeBranch.label, activePhoto.branches, effectiveRecipe]);

  const handleLoupeMove = useCallback((uvX: number, uvY: number) => {
    setLoupe((prev) => ({ ...prev, uvX, uvY }));
  }, []);

  const navItems: Array<{ id: ViewMode; label: string; shortLabel: string; icon: React.ReactNode; keyHint: string }> = [
    { id: "gallery", label: "相册", shortLabel: "相册", icon: <LayoutGrid />, keyHint: "G" },
    { id: "darkroom", label: "调色", shortLabel: "调色", icon: <SlidersHorizontal />, keyHint: "1" },
    { id: "split2", label: "左右对比", shortLabel: "左右对比", icon: <Columns2 />, keyHint: "2" },
    { id: "split4", label: "四图对比", shortLabel: "四图对比", icon: <Grid2x2 />, keyHint: "4" },
    { id: "genemap", label: "预设库", shortLabel: "预设库", icon: <Sparkles />, keyHint: "M" },
  ];

  const imgAspect = activeScene ? activeScene.width / Math.max(1, activeScene.height) : 1.5;

  return (
    <div
      className="flex h-screen w-screen flex-col overflow-hidden"
      style={{ background: "var(--alba-canvas)", color: "var(--alba-text)" }}
    >
      {/* ── 顶部 Liquid Glass 光学导航栏（统一 sm 控件高度 · 组间 ≥8px 间距 · 严守 layout.md） ── */}
      <header
        className="flex h-[48px] shrink-0 items-center justify-between gap-2 border-b px-3"
        style={{
          background: "var(--alba-panel)",
          borderColor: "var(--alba-border)",
        }}
      >
        <div className="flex min-w-0 shrink-0 items-center gap-2">
          <GlassButton
            size="sm"
            material="tinted"
            aria-label="折叠左侧图库与胶片带"
            title="折叠左侧图库与胶片带 (Tab)"
            onClick={() =>
              setLeftOpen((v) => {
                const next = !v;
                if (next && isCompactWindow) setAiDrawerOpen(false);
                return next;
              })
            }
            className="w-8 !px-0 bg-white/90 text-[#1c1c1e] dark:bg-[#2d2d34] dark:text-[#ececef]"
            icon={
              <PanelLeft
                style={{ color: leftOpen ? "var(--alba-accent)" : "var(--alba-muted)" }}
              />
            }
          />

          <div className="flex shrink-0 items-center gap-1.5 whitespace-nowrap px-0.5">
            <span
              className="inline-block h-2.5 w-2.5 rounded-full"
              style={{
                background:
                  "conic-gradient(from 220deg, var(--alba-accent) 0deg 140deg, var(--alba-subtle) 140deg 360deg)",
              }}
            />
            <span className="text-[12px] font-semibold tracking-wide">Alba</span>
            <span className="hidden text-[11px] 2xl:inline" style={{ color: "var(--alba-muted)" }}>
              晨曦
            </span>
          </div>

          {/* 苹果级三态自适应工作台切换透镜：极简 · 专业 · 实验室 (Alt+1 / Alt+2 / Alt+3) */}
          <AlbaGlassTabs<WorkspaceMode>
            aria-label="工作台模式"
            testId="workspace-mode-capsule"
            size="sm"
            value={workspaceMode}
            onValueChange={switchWorkspaceMode}
            options={[
              {
                value: "instant",
                label: "快速修图",
                title: "快速修图 (Alt+1)",
                testId: "workspace-mode-instant",
              },
              {
                value: "pro",
                label: "专业调色",
                title: "专业调色 (Alt+2)",
                testId: "workspace-mode-pro",
              },
              {
                value: "hyperlab",
                label: "创意工坊",
                title: "创意工坊 (Alt+3)",
                testId: "workspace-mode-hyperlab",
              },
            ]}
          />

          <div className="hidden min-w-0 items-center gap-1.5 text-[11px] 2xl:flex">
            <span style={{ color: "var(--alba-border-strong)" }}>|</span>
            <span className="max-w-[136px] truncate font-mono font-medium">{activePhoto.filename}</span>
          </div>
        </div>

        {/* 中央一体化视图折射透镜分段导航 */}
        <AlbaGlassTabs<ViewMode>
          aria-label="视图切换"
          size="sm"
          value={viewMode}
          onValueChange={setViewMode}
          options={navItems.map((item) => ({
            value: item.id,
            label: item.shortLabel,
            labelClassName: "hidden xl:inline",
            icon: item.icon,
            title: `${item.label} (${item.keyHint})`,
            testId: `nav-${item.id}`,
          }))}
        />

        {/* 右侧：组合玻璃工具条（创意工坊 / 实验室 / 昼夜 / 命令 / AI / 协同 / 反馈）+ 8px 间距 + 晨曦琥珀导出主按钮 */}
        <div className="flex shrink-0 items-center gap-2">
          <GlassButtonGroup
            aria-label="工作台动作"
            size="sm"
            material="tinted"
            className="bg-white/90 text-[#1c1c1e] dark:bg-[#2d2d34] dark:text-[#ececef]"
          >
            <GlassButtonGroupItem
              data-testid="topbar-creative-btn"
              onClick={() => {
                setCreativeInitialOp(null);
                setCreativeModalOpen(true);
              }}
              aria-label="拼图与合成"
              title="拼图与多图合成"
              className="!px-2.5 text-[11px]"
              style={{ color: creativeModalOpen ? "var(--alba-accent)" : undefined }}
            >
              <Layers style={{ color: "var(--alba-accent)" }} />
              <span className="hidden xl:inline">拼图与合成</span>
            </GlassButtonGroupItem>

            <GlassButtonGroupItem
              data-testid="topbar-hyperlab-btn"
              onClick={() => {
                setWorkspaceMode("hyperlab");
                setHyperLabOpen(true);
              }}
              aria-label="创意工坊"
              title="创意工坊 (Alt+3)"
              className="!px-2.5 text-[11px]"
              style={{ color: hyperLabOpen ? "var(--alba-accent)" : undefined }}
            >
              <FlaskConical style={{ color: "var(--alba-accent)" }} />
              <span className="hidden xl:inline">创意工坊</span>
            </GlassButtonGroupItem>

            <GlassButtonGroupSeparator />

            <GlassButtonGroupItem
              onClick={() => setTheme((t) => (t === "night" ? "day" : "night"))}
              aria-label={theme === "night" ? "切换浅色界面" : "切换深色界面"}
              title="切换深色 / 浅色界面 (B)"
              className="!px-2"
            >
              {theme === "night" ? <Moon /> : <Sun />}
            </GlassButtonGroupItem>

            <GlassButtonGroupItem
              onClick={() => setPaletteOpen(true)}
              aria-label="快捷命令搜索"
              title="快捷命令搜索 (Ctrl+K)"
              className="!px-2"
            >
              <Command />
            </GlassButtonGroupItem>

            <GlassButtonGroupItem
              onClick={toggleAiDrawer}
              aria-label="AI 助手"
              title="展开/收起 AI 修图助手 (A)"
              className="!px-2.5 text-[11px]"
              style={{ color: aiDrawerOpen ? "var(--alba-accent)" : undefined }}
            >
              <Bot />
              <span className="hidden 2xl:inline">AI 助手</span>
            </GlassButtonGroupItem>

            <GlassButtonGroupItem
              onClick={() => setSyncModalOpen(true)}
              aria-label="连接手机"
              title="连接手机（看片、发灵感与远程修图）"
              className="!px-2"
            >
              <Smartphone style={{ color: "var(--alba-accent)" }} />
            </GlassButtonGroupItem>

            <GlassButtonGroupItem
              onClick={() => setFeedbackOpen(true)}
              aria-label="诊断与更新"
              title="一键诊断、检查新版本与反馈"
              className="!px-2"
            >
              <MessageSquarePlus />
            </GlassButtonGroupItem>
          </GlassButtonGroup>

          <GlassButton
            size="sm"
            material="tinted"
            data-testid="topbar-export-btn"
            onClick={() => setExportModalOpen(true)}
            title="导出照片 (Ctrl+E)"
            icon={<Download />}
            iconPosition="start"
            className="bg-[#733f07] px-3.5 text-[12px] text-white dark:bg-[#e2b478] dark:text-[#18181a]"
          >
            导出
          </GlassButton>
        </div>
      </header>

      {/* ── 主工作区（Glass on the controls, plain panels · ISO 3664 精准中性灰圆角面板） ── */}
      <div className="flex min-h-0 flex-1 gap-2 overflow-hidden p-2">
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
          onSelectAlbum={(nextAlbumId) => {
            flushPendingEditsAndWal();
            setActiveAlbumId(nextAlbumId);
          }}
          onCreateAlbum={(name) => {
            setAlbums((prev) => [
              ...prev,
              {
                id: `alb-${Date.now()}-${Math.random().toString(36).slice(2, 5)}`,
                name,
                trashedAt: null,
              },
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
            selectPhotoSafely(id);
            if (viewMode === "gallery") setViewMode("darkroom");
          }}
          onRatePhoto={(id, rating) => {
            setPhotos((ps) => ps.map((p) => (p.id === id ? { ...p, rating } : p)));
            setUserTasteVotes((prev) => ({
              ...prev,
              [id]: { ...prev[id], rating },
            }));
          }}
          onFlagPhoto={(id, flag: PhotoFlag) => {
            setPhotos((ps) => ps.map((p) => (p.id === id ? { ...p, flag } : p)));
            setUserTasteVotes((prev) => ({
              ...prev,
              [id]: { ...prev[id], flag },
            }));
          }}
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
          onScanRawFolder={handleScanRawFolder}
          onOpenRawPaths={handleOpenRawPaths}
          recentFolders={recentFolders}
          previewFailedIds={previewFailedIds}
          onRetryPreview={retryLoadAssetScene}
        />

        {/* 中央零拷贝 GPU 主视口区 */}
        <main className="relative flex min-w-0 flex-1 flex-col overflow-hidden">
          {scanErrorNotice && scanErrorNotice.length > 0 && (
            <div
              data-testid="scan-error-notice"
              className="mb-1.5 flex items-center justify-between gap-2 rounded-xl border px-3 py-1.5 text-[11px]"
              style={{
                background: "rgba(224, 90, 79, 0.12)",
                borderColor: "rgba(224, 90, 79, 0.45)",
                color: "var(--alba-text)",
              }}
            >
              <div className="min-w-0 truncate">
                扫描发现 {scanErrorNotice.length} 条文件或修图方案异常：{scanErrorNotice.slice(0, 2).join("；")}
                {scanErrorNotice.length > 2 ? ` 等共 ${scanErrorNotice.length} 项` : ""}
              </div>
              <button
                type="button"
                onClick={() => setScanErrorNotice(null)}
                className="shrink-0 rounded px-2 py-0.5 text-[10px] font-medium"
                style={{ background: "var(--alba-surface)", color: "var(--alba-muted)" }}
              >
                知道了
              </button>
            </div>
          )}
          <div className="relative min-h-0 flex-1">
            {viewMode === "gallery" && (
              <div className="h-full overflow-y-auto p-6" data-testid="gallery-view">
                <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h2 className="m-0 text-[15px] font-semibold">相册与选片</h2>
                    <p className="m-0 text-[11px]" style={{ color: "var(--alba-muted)" }}>
                      双击照片进入调色 · 勾选 2 张及以上可进行 HDR、全景或多帧降噪合成
                    </p>
                  </div>

                  {/* 多选计算摄影快捷液态玻璃工具条 */}
                  {selectedGalleryIds.length >= 2 && (
                    <div
                      data-testid="gallery-computational-bar"
                      className="flex items-center gap-2"
                    >
                      <span
                        className="flex items-center gap-1 text-[11px] font-semibold"
                        style={{ color: "var(--alba-accent)" }}
                      >
                        <Wand2 size={12} />
                        已选 {selectedGalleryIds.length} 张
                      </span>
                      <GlassButtonGroup
                        aria-label="多张照片合成"
                        size="sm"
                        material="tinted"
                        className="bg-white/90 text-[#1c1c1e] dark:bg-[#2d2d34] dark:text-[#ececef]"
                      >
                        <GlassButtonGroupItem
                          data-testid="comp-hdr-btn"
                          onClick={() => void handleComputationalAction("hdr")}
                          className="!px-2.5 text-[11px]"
                          style={{ color: "var(--alba-accent)" }}
                        >
                          HDR 高动态合成
                        </GlassButtonGroupItem>
                        <GlassButtonGroupItem
                          data-testid="comp-pano-btn"
                          onClick={() => void handleComputationalAction("pano")}
                          className="!px-2.5 text-[11px]"
                        >
                          全景无缝拼接
                        </GlassButtonGroupItem>
                        <GlassButtonGroupItem
                          data-testid="comp-stack-btn"
                          onClick={() => void handleComputationalAction("stack")}
                          className="!px-2.5 text-[11px]"
                        >
                          多帧降噪
                        </GlassButtonGroupItem>
                        <GlassButtonGroupSeparator />
                        <GlassButtonGroupItem
                          onClick={() => setSelectedGalleryIds([])}
                          className="!px-2 text-[11px]"
                          style={{ color: "var(--alba-muted)" }}
                        >
                          取消
                        </GlassButtonGroupItem>
                      </GlassButtonGroup>
                    </div>
                  )}
                </div>

                <div className="grid grid-cols-2 gap-4 lg:grid-cols-3 xl:grid-cols-4">
                  {navigablePhotos
                    .map((p) => {
                      const checked = selectedGalleryIds.includes(p.id);
                      return (
                        <div
                          key={p.id}
                          onClick={(e) => {
                            if (e.ctrlKey || e.metaKey) {
                              setSelectedGalleryIds((prev) =>
                                prev.includes(p.id)
                                  ? prev.filter((x) => x !== p.id)
                                  : [...prev, p.id],
                              );
                            } else {
                              selectPhotoSafely(p.id);
                            }
                          }}
                          onDoubleClick={() => {
                            selectPhotoSafely(p.id);
                            setViewMode("darkroom");
                          }}
                          className="group relative cursor-pointer overflow-hidden rounded-xl border transition-transform hover:-translate-y-0.5"
                          style={{
                            background: "var(--alba-panel)",
                            borderColor:
                              checked || p.id === activePhoto.id
                                ? "var(--alba-accent)"
                                : "var(--alba-border)",
                          }}
                        >
                          {/* 左上角多选勾选框 */}
                          <button
                            type="button"
                            data-testid={`gallery-check-${p.id}`}
                            onClick={(e) => {
                              e.stopPropagation();
                              setSelectedGalleryIds((prev) =>
                                prev.includes(p.id)
                                  ? prev.filter((x) => x !== p.id)
                                  : [...prev, p.id],
                              );
                            }}
                            title="勾选参与多张照片合成"
                            className="absolute top-2 left-2 z-10 rounded p-0.5 transition-opacity"
                            style={{
                              background: checked
                                ? "var(--alba-accent)"
                                : "rgba(18, 18, 20, 0.72)",
                              color: checked ? "var(--alba-accent-fg)" : "#ececef",
                            }}
                          >
                            {checked ? <CheckSquare size={14} /> : <Square size={14} />}
                          </button>

                          <div className="relative aspect-[3/2] bg-black/30">
                            {p.isDemoSample && (
                              <span
                                className="absolute top-2 right-2 z-10 rounded px-1.5 py-0.5 font-mono text-[9px] font-semibold"
                                style={{ background: "rgba(115, 63, 7, 0.88)", color: "#ececef" }}
                              >
                                演示样片
                              </span>
                            )}
                            {!p.isDemoSample && typeof p.cullScore === "number" && p.cullScore >= 0.7 && (
                              <span
                                data-testid={`gallery-ai-cull-badge-${p.id}`}
                                className="absolute right-2 bottom-2 z-10 inline-flex items-center gap-1 rounded-full px-1.5 py-0.5 font-mono text-[9px] font-medium"
                                style={{
                                  background: "rgba(18, 18, 22, 0.78)",
                                  color: "#d8dce6",
                                  border: "1px solid rgba(255, 255, 255, 0.14)",
                                }}
                                title={`AI 自动初筛画质与构图综合评分：${Math.round(p.cullScore * 100)} 分（独立于用户/相机星级）`}
                              >
                                <span className="h-1.5 w-1.5 rounded-full" style={{ background: "#5fa8d3" }} />
                                精选 {Math.round(p.cullScore * 100)} 分
                              </span>
                            )}
                            {thumbs[p.id] ? (
                              <img
                                src={thumbs[p.id]}
                                alt={p.filename}
                                className="h-full w-full object-cover"
                              />
                            ) : previewFailedIds[p.id] ? (
                              <div
                                className="flex h-full w-full flex-col items-center justify-center gap-1.5 text-[10px]"
                                style={{
                                  background: "linear-gradient(135deg, #1d1d21 0%, #26262c 100%)",
                                  color: "var(--alba-muted)",
                                }}
                              >
                                <span>预览加载失败</span>
                                <button
                                  type="button"
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    retryLoadAssetScene(p.id, p.filePath);
                                  }}
                                  className="rounded px-2 py-0.5 text-[10px] font-medium"
                                  style={{
                                    background: "var(--alba-accent-soft)",
                                    color: "var(--alba-accent)",
                                  }}
                                >
                                  重试
                                </button>
                              </div>
                            ) : (
                              <div
                                className="flex h-full w-full flex-col items-center justify-center gap-1 text-[10px]"
                                style={{
                                  background: "linear-gradient(135deg, #1d1d21 0%, #26262c 100%)",
                                  color: "var(--alba-subtle)",
                                }}
                              >
                                <span className="h-3 w-3 animate-pulse rounded-full" style={{ background: "var(--alba-accent-soft)" }} />
                                <span>加载预览…</span>
                              </div>
                            )}
                          </div>
                          <div className="px-2.5 py-2">
                            <div className="flex items-center justify-between gap-1">
                              <span className="truncate font-mono text-[11px] font-semibold">
                                {p.filename}
                              </span>
                              <span className="shrink-0 text-[10px]" style={{ color: "var(--alba-accent)" }}>
                                {"★".repeat(p.rating)}
                              </span>
                            </div>
                            <div className="mt-0.5 truncate text-[10px]" style={{ color: "var(--alba-muted)" }}>
                              {p.isDemoSample
                                ? "演示样片 · 内置示例图（非本机原片）"
                                : `${p.camera} · ${p.megapixels} · ${p.branches.length} 个版本`}
                            </div>
                          </div>
                        </div>
                      );
                    })}
                </div>
              </div>
            )}

            {viewMode === "darkroom" && (
              <GpuViewport
                scene={activeScene}
                isPlaceholderLoading={Boolean(activePhoto.filePath) && !activeScene}
                darkroomBaseLoading={darkroomBaseLoading}
                darkroomBaseDcp={darkroomBaseDcpMap[activePhoto.id] ?? null}
                bakedPreviewUrl={bakedPreview && bakedPreview.photoId === activePhoto.id ? bakedPreview.url : null}
                bakedPreviewLabel={bakedPreview && bakedPreview.photoId === activePhoto.id ? bakedPreview.label : null}
                onDismissBakedPreview={() => setBakedPreview(null)}
                recipe={effectiveRecipe}
                viewport={viewport}
                loupe={loupe}
                showOriginal={showOriginal}
                showClipping={showClipping}
                splitCurtainX={splitCurtainX}
                toolMode={toolMode}
                showMaskOverlay={showMaskOverlay}
                selectedMaskId={selectedMaskId}
                selectedSpotId={selectedSpotId}
                spotBrushMode={spotBrushMode}
                spotBrushRadius={spotBrushRadius}
                spotBrushFeather={spotBrushFeather}
                spotBrushOpacity={spotBrushOpacity}
                aiPins={aiPins}
                selectedPinId={selectedPinId}
                softProofSpace={softProofSpace}
                softProofLabel={softProofAnalysis.label}
                softProofOutOfGamutPct={effectiveSoftProofOog}
                softProofWarningUrl={desktopSoftProofWarningUrl}
                softProofFilter={softProofAnalysis.cssFilter}
                softProofPaperTint={softProofAnalysis.paperTintOverlay}
                label={activePreviewLabel ? `预览：${activePreviewLabel}` : activeBranch.label}
                sublabel={`${Math.round(viewport.zoom * 100)}%`}
                active
                onViewportChange={setViewport}
                onLoupeMove={handleLoupeMove}
                onTelemetry={setTelemetry}
                onSplitCurtainChange={setSplitCurtainX}
                onCropChange={(nextCrop) =>
                  handlePatchRecipe(
                    { geometry: { ...effectiveRecipe.geometry, crop: nextCrop } },
                    "交互裁切构图",
                  )
                }
                onUpdateMask={(maskId, patch) =>
                  handlePatchRecipe(
                    {
                      masks: effectiveRecipe.masks.map((m) =>
                        m.id === maskId ? { ...m, ...patch } : m,
                      ),
                    },
                    "调整局部蒙版",
                  )
                }
                onAddSpot={(spot) => {
                  commitRecipe(
                    (prev) => ({ ...prev, spots: [...prev.spots, spot] }),
                    true,
                    { label: "新增污点消除", author: "human" },
                  );
                  setSelectedSpotId(spot.id);
                  flashToast(`已添加第 ${effectiveRecipe.spots.length + 1} 个实时污点消除点`);
                }}
                onUpdateSpot={(spotId, patch) =>
                  handlePatchRecipe(
                    {
                      spots: effectiveRecipe.spots.map((s) =>
                        s.id === spotId ? { ...s, ...patch } : s,
                      ),
                    },
                    "调整污点消除",
                  )
                }
                onSelectSpot={setSelectedSpotId}
                onAddPin={(pin) => {
                  setActivePins((prev) => [...prev, pin]);
                  setSelectedPinId(pin.id);
                  openAiDrawer();
                  flashToast(`已添加标点 #${pin.index} · 可直接输入批注并告诉 AI`);
                }}
                onUpdatePin={(pinId, patch) =>
                  setActivePins((prev) =>
                    prev.map((p) => (p.id === pinId ? { ...p, ...patch } : p)),
                  )
                }
                onDeletePin={(pinId) => {
                  setActivePins((prev) => prev.filter((p) => p.id !== pinId));
                  setSelectedPinId((cur) => (cur === pinId ? null : cur));
                }}
                onSelectPin={setSelectedPinId}
                onPinPopoverTopBandChange={setPinPopoverInTopBand}
                onRegisterExporter={handleRegisterExporter}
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
                  label="原图"
                  sublabel="同步缩放与平移"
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
                  showMaskOverlay={showMaskOverlay}
                  selectedMaskId={selectedMaskId}
                  label={`调色后 · ${activeBranch.label}`}
                  sublabel={
                    effectiveRecipe.toneMapper === "agx"
                      ? "自然高光"
                      : effectiveRecipe.toneMapper === "sigmoid"
                        ? "胶片反差"
                        : effectiveRecipe.toneMapper === "filmic"
                          ? "电影质感"
                          : "原片直出"
                  }
                  active
                  onViewportChange={setViewport}
                  onLoupeMove={handleLoupeMove}
                  onTelemetry={setTelemetry}
                  onRegisterExporter={handleRegisterExporter}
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
                    onRegisterExporter={idx === 1 ? handleRegisterExporter : undefined}
                    onSelect={() => {
                      if (idx >= 2) {
                        commitRecipe(() => normalizeRecipe(q.recipe), true);
                        flashToast(`已采纳 ${q.label} 到当前调色`);
                      }
                    }}
                  />
                ))}
              </div>
            )}

            {viewMode === "genemap" && (
              <div
                data-testid="genemap-view-layout"
                className="grid h-full w-full gap-2 p-2"
                style={{
                  gridTemplateColumns: isCompactWindow
                    ? "minmax(0, 1fr) 316px"
                    : "minmax(0, 1fr) 360px",
                }}
              >
                <GpuViewport
                  scene={activeScene}
                  recipe={effectiveRecipe}
                  viewport={viewport}
                  loupe={loupe}
                  showOriginal={showOriginal}
                  showClipping={showClipping}
                  label={activePreviewLabel ?? `当前效果 · ${activeBranch.label}`}
                  sublabel="在右侧预设库悬停或拖动即可实时预览"
                  active
                  onViewportChange={setViewport}
                  onLoupeMove={handleLoupeMove}
                  onTelemetry={setTelemetry}
                  onRegisterExporter={handleRegisterExporter}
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
                      if (!d) {
                        clearTransientPreview("genemap-view");
                      } else {
                        setTransientPreview("genemap-view", currentBranchScopeKey, {
                          delta: d,
                          label: lbl ?? null,
                        });
                      }
                    }}
                    onApplyPreset={(preset) => {
                      commitRecipe(
                        (prev) => normalizeRecipe({ ...prev, ...preset.delta }),
                        true,
                        { label: `预设 · ${preset.name}`, author: "preset" },
                      );
                      clearTransientPreview();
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
                    onImportPresetsFolder={handleImportPresetsFolder}
                  />
                </div>
              </div>
            )}

            {/* 主画布底部悬浮 Liquid Glass 光学折射灵动岛（外层 pointer-events-none 绝不拦截落针与拖拽！） */}
            <div className="pointer-events-none absolute inset-x-0 bottom-3 z-20 flex justify-center px-3">
              <div className="pointer-events-auto max-w-full overflow-visible" data-testid="canvas-floating-island">
                <GlassButtonGroup
                  aria-label="画布光学检视工具"
                  material="tinted"
                  size="sm"
                  className={
                    theme === "night"
                      ? "bg-[#222226]/75 text-zinc-100"
                      : "bg-white/75 text-zinc-900"
                  }
                >
                  <GlassButtonGroupItem
                    onClick={() =>
                      setViewport((v) =>
                        Math.abs(v.zoom - 1) < 0.08
                          ? { zoom: 2.5, panX: 0, panY: 0 }
                          : { zoom: 1, panX: 0, panY: 0 },
                      )
                    }
                    title="点击或双击画布切换适应/放大"
                    className="!px-2.5 font-mono text-[11px] tabular-nums"
                  >
                    <ZoomIn />
                    <span>{Math.round(viewport.zoom * 100)}%</span>
                  </GlassButtonGroupItem>

                  <GlassButtonGroupItem
                    onPointerDown={() => setLoupe((l) => ({ ...l, active: true }))}
                    onPointerUp={() => setLoupe((l) => ({ ...l, active: false }))}
                    onPointerLeave={() => setLoupe((l) => ({ ...l, active: false }))}
                    title="按住 Z 键在光标处开启 1:1 放大镜"
                    className="!px-2.5 text-[11px]"
                    style={{ color: loupe.active ? "var(--alba-accent)" : undefined }}
                  >
                    1:1 放大 (Z)
                  </GlassButtonGroupItem>

                  <GlassButtonGroupItem
                    onPointerDown={() => setShowOriginal(true)}
                    onPointerUp={() => setShowOriginal(false)}
                    onPointerLeave={() => setShowOriginal(false)}
                    title="按住 \ 键查看原图对比"
                    className="!px-2.5 text-[11px]"
                    style={{ color: showOriginal ? "var(--alba-accent)" : undefined }}
                  >
                    原图 (\)
                  </GlassButtonGroupItem>

                  <GlassButtonGroupItem
                    onClick={() => {
                      if (viewMode !== "darkroom") setViewMode("darkroom");
                      setSplitCurtainX((x) => (x >= 0 ? -1 : 0.5));
                    }}
                    title="切换左右对比滑帘"
                    className="!px-2.5 text-[11px]"
                    style={{ color: splitCurtainX >= 0 ? "var(--alba-accent)" : undefined }}
                  >
                    对比滑帘
                  </GlassButtonGroupItem>

                  <GlassButtonGroupSeparator />

                  <GlassButtonGroupItem asChild>
                    <button
                      ref={softProofBtnRef}
                      type="button"
                      data-testid="soft-proof-toggle-btn"
                      onClick={cycleSoftProof}
                      title="色彩预览 (S)：循环切换 关 / sRGB / Display P3 / AdobeRGB / 艺术微喷纸张"
                      className="inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap !px-2.5 text-[11px] font-medium"
                      style={{
                        color:
                          softProofSpace !== "off"
                            ? effectiveSoftProofOog > 4
                              ? theme === "night"
                                ? "#ff8b82"
                                : "#b42318"
                              : "var(--alba-accent)"
                            : undefined,
                      }}
                    >
                      <Eye size={13} className="shrink-0" />
                      <span className="whitespace-nowrap">
                        {softProofSpace === "off"
                          ? "色彩预览 (S)"
                          : `${softProofSpace === "fine-art-paper" ? "微喷" : softProofSpace === "display-p3" ? "P3" : softProofSpace === "adobe-rgb" ? "印刷" : "sRGB"} ${effectiveSoftProofOog.toFixed(1)}%`}
                      </span>
                    </button>
                  </GlassButtonGroupItem>
                </GlassButtonGroup>
              </div>
            </div>

            {/* 手机灵感推送待套用浮条（未分析完成的灵感显示“等待分析”，仅真实应用且 ACK 后才移除） */}
            {pendingInspirations.length > 0 && (() => {
              const insp = pendingInspirations[0];
              const inspRecipe = insp.reversed_recipe ?? insp.recipe;
              const waitingAnalysis = !inspRecipe || Boolean(insp.llm_analysis_deferred);
              return (
                <div
                  data-testid="mobile-inspiration-banner"
                  className="alba-toast-glass absolute right-4 bottom-14 z-30 flex max-w-[460px] items-center gap-2 rounded-2xl px-3.5 py-2.5 text-[11px]"
                  style={{
                    borderColor: "var(--alba-accent)",
                    color: "var(--alba-text)",
                  }}
                >
                  <Smartphone size={14} className="shrink-0" style={{ color: "var(--alba-accent)" }} />
                  <div className="min-w-0 flex-1">
                    <div className="truncate font-semibold">
                      收到手机灵感（待处理 {pendingInspirations.length} 条）
                    </div>
                    <div className="truncate text-[10px]" style={{ color: "var(--alba-muted)" }}>
                      {waitingAnalysis
                        ? "正在分析参考图色彩，完成后即可套用"
                        : insp.summary || insp.note || insp.filename || "来自已连接手机"}
                    </div>
                  </div>
                  <GlassButton
                    size="sm"
                    material="tinted"
                    disabled={waitingAnalysis}
                    onClick={async () => {
                      if (waitingAnalysis || !inspRecipe) {
                        flashToast("该灵感仍在分析中，请稍后再试");
                        return;
                      }
                      // R3-04：点击瞬间立即锁死目标资产、分支与基准修订，绝不受异步期间切图影响！
                      const targetAssetId = activePhotoRef.current.id;
                      const targetBranchId = activeBranchRef.current.id;
                      const targetBranchKey = `${targetAssetId}::${targetBranchId}`;
                      const targetBaseRevision = branchRevisionByKeyRef.current[targetBranchKey] ?? 0;
                      const recipeDelta = inspRecipe;

                      const ackRes = await albaBridge.syncAckPendingInspiration(insp.id);
                      if (!ackRes.ok || ackRes.data !== true) {
                        flashToast(
                          ackRes.ok
                            ? "该灵感已被处理或已过期，未修改任何照片"
                            : `确认失败（已保留待重试）：${ackRes.error}`,
                        );
                        return;
                      }

                      const targetPhoto = photosRef.current.find((p) => p.id === targetAssetId);
                      const targetBranch = targetPhoto?.branches.find((b) => b.id === targetBranchId);
                      if (!targetPhoto || !targetBranch) {
                        setPendingInspirations((prev) => prev.filter((item) => item.id !== insp.id));
                        flashToast("灵感已确认，但原目标照片或分支已不在当前会话");
                        return;
                      }

                      const nextRec = normalizeRecipe({ ...targetBranch.recipe, ...recipeDelta });
                      const currentRev = branchRevisionByKeyRef.current[targetBranchKey] ?? 0;
                      if (currentRev !== targetBaseRevision) {
                        handleForkBranch(
                          `手机灵感 · ${insp.filename || "随手分享"}`,
                          nextRec,
                          "mobile",
                          {
                            targetPhotoId: targetAssetId,
                            parentBranchId: targetBranchId,
                            baselineRecipe: deepCloneRecipe(targetBranch.recipe),
                            stepReason: insp.summary || insp.note || "从已配对手机套用灵感配方",
                            activate: targetAssetId === activePhotoRef.current.id,
                          },
                        );
                      } else {
                        commitRecipeToTarget(targetAssetId, targetBranchId, () => nextRec, true, {
                          label: `手机灵感 · ${insp.filename || "随手分享"}`,
                          reason: insp.summary || insp.note || "从已配对手机套用灵感配方",
                          author: "mobile",
                        });
                      }
                      setPendingInspirations((prev) => prev.filter((item) => item.id !== insp.id));
                      flashToast(`已将手机灵感应用到「${targetPhoto.filename}」`);
                    }}
                    className="bg-[#733f07] px-2.5 text-[11px] text-white disabled:opacity-50 dark:bg-[#e2b478] dark:text-[#18181a]"
                  >
                    {waitingAnalysis ? "等待分析" : "预览并套用"}
                  </GlassButton>
                  <GlassButton
                    size="sm"
                    material="tinted"
                    onClick={async () => {
                      const ackRes = await albaBridge.syncAckPendingInspiration(insp.id);
                      if (!ackRes.ok || ackRes.data !== true) {
                        flashToast(
                          ackRes.ok
                            ? "忽略失败，该条灵感已保留"
                            : `忽略失败：${ackRes.error}`,
                        );
                        return;
                      }
                      setPendingInspirations((prev) => prev.filter((item) => item.id !== insp.id));
                    }}
                    className="bg-white/80 px-2.5 text-[11px] text-[#45454d] dark:bg-[#32323a] dark:text-[#c8c8d0]"
                  >
                    忽略
                  </GlassButton>
                </div>
              );
            })()}

            {/* 轻柔悬浮反馈 Toast（落针批注卡片打开时自动避让至顶部安全带或底栏，绝不遮挡批注输入框） */}
            {toastMsg && (() => {
              const isPinPopoverOpen =
                viewMode === "darkroom" &&
                toolMode === "pin" &&
                Boolean(selectedPinId && aiPins.some((p) => p.id === selectedPinId));
              const toastAtTop = isPinPopoverOpen && !pinPopoverInTopBand;
              return (
                <div
                  data-testid="app-toast"
                  className={`alba-toast-glass pointer-events-none absolute right-4 ${toastAtTop ? "top-10" : "bottom-24"} z-30 max-w-[min(420px,calc(100%-2rem))] truncate rounded-full px-3.5 py-1.5 text-[11px] font-medium`}
                  style={{
                    borderColor: "var(--alba-accent)",
                    color: "var(--alba-text)",
                  }}
                >
                  {toastMsg}
                </div>
              );
            })()}
          </div>

          {/* ── 底部精简平素状态条（28px · GPU / F16 / WAL / FPS · 1280px 严格单行零溢出） ── */}
          <footer
            className="mt-1.5 flex h-[28px] shrink-0 items-center justify-between gap-2 overflow-hidden rounded-xl border px-3 text-[10px]"
            style={{
              background: "var(--alba-panel)",
              borderColor: "var(--alba-border)",
            }}
          >
            <div className="flex min-w-0 items-center gap-2 truncate" style={{ color: "var(--alba-muted)" }}>
              <span className="truncate font-mono font-medium" style={{ color: "var(--alba-text)" }}>
                {activePhoto.filename}
              </span>
              <span className="hidden truncate sm:inline">· {activeBranch.label}</span>
            </div>

            <div className="flex shrink-0 items-center gap-1.5 tabular-nums">
              <span
                data-testid="telemetry-backend"
                className="shrink-0 whitespace-nowrap rounded px-1.5 py-0.5 font-medium"
                style={{
                  background:
                    telemetry.backend === "webgpu"
                      ? "rgba(88, 184, 122, 0.16)"
                      : "var(--alba-accent-soft)",
                  color:
                    telemetry.backend === "webgpu" ? "var(--alba-ok)" : "var(--alba-accent)",
                }}
                title={`${telemetry.fallbackReason ? `${telemetry.fallbackReason} · ` : ""}渲染引擎：${telemetry.backend.toUpperCase()}${telemetry.shaderF16 ? " (F16)" : ""} · ${telemetry.adapterName} · ${telemetry.fps !== null ? `${telemetry.fps} FPS` : "空闲"} · 帧间隔 ${(telemetry.presentP95Ms ?? telemetry.frameP95Ms).toFixed(1)} ms · 提交 ${telemetry.submitP95Ms.toFixed(1)} ms`}
              >
                {telemetry.backend === "canvas2d" ? "节能模式" : "硬件加速"}
              </span>

              <span
                data-testid="hud-wal-badge"
                className="hidden shrink-0 items-center gap-1 whitespace-nowrap rounded border px-1.5 py-0.5 lg:inline-flex"
                style={{
                  borderColor:
                    walStatus === "ready" ? "rgba(88, 184, 122, 0.35)" : "var(--alba-danger)",
                  background:
                    walStatus === "ready" ? "rgba(88, 184, 122, 0.10)" : "rgba(224, 90, 79, 0.16)",
                  color: walStatus === "ready" ? "var(--alba-ok)" : "#ff8b82",
                }}
                title={
                  walStatus === "ready"
                    ? `自动暂存已开启 · 最近暂存 ${walSavedAt}`
                    : "暂存空间已满，请按 Ctrl+S 自动保存到同目录修图记录（不改原片）"
                }
              >
                <ShieldCheck size={10} />
                {walStatus === "ready" ? "自动暂存" : "暂存空间已满，请按 Ctrl+S 保存"}
              </span>

              <span
                data-testid="hud-gpu-yield-badge"
                className="hidden shrink-0 items-center gap-1 whitespace-nowrap rounded border px-1.5 py-0.5 2xl:inline-flex"
                style={{
                  borderColor: "var(--alba-border-strong)",
                  background: "var(--alba-surface)",
                  color: "var(--alba-accent)",
                }}
                title="前台画布优先，后台任务自动避让以保持流畅"
              >
                <Gauge size={10} />
                性能正常
              </span>
            </div>
          </footer>
        </main>

        {/* ── 右侧全功能专业暗房控台（308px · 预设风格库独立视图下自动让位以保证预览画布宽阔） ── */}
        {rightDevelopOpen && viewMode !== "genemap" && (
          <aside className="alba-plain-panel flex h-full w-[308px] shrink-0 flex-col overflow-hidden rounded-2xl">
            {/* 控台顶部液态玻璃标签 + 撤销/重做/重置 */}
            <div
              className="flex items-center justify-between gap-2 border-b px-2.5 py-2"
              style={{ borderColor: "var(--alba-border)" }}
            >
              <GlassTabs<"develop" | "presets">
                aria-label="右侧面板模式"
                size="sm"
                value={rightTab}
                onValueChange={setRightTab}
                highlightClassName="bg-white dark:bg-[#3a3a42] shadow-xs"
                options={[
                  { value: "develop", label: "专业调色" },
                  { value: "presets", label: "预设库" },
                ]}
              />

              <GlassButtonGroup
                aria-label="历史撤销与重置"
                size="sm"
                material="tinted"
                className="bg-white/90 text-[#1c1c1e] dark:bg-[#2d2d34] dark:text-[#ececef]"
              >
                <GlassButtonGroupItem
                  onClick={handleUndo}
                  disabled={undoStack.length === 0}
                  aria-label="撤销"
                  title="撤销 (Ctrl+Z)"
                  className="!px-2"
                >
                  <Undo2 />
                </GlassButtonGroupItem>
                <GlassButtonGroupItem
                  onClick={handleRedo}
                  disabled={redoStack.length === 0}
                  aria-label="重做"
                  title="重做 (Ctrl+Shift+Z)"
                  className="!px-2"
                >
                  <Redo2 />
                </GlassButtonGroupItem>
                <GlassButtonGroupItem
                  onClick={() => {
                    commitRecipe(() => cloneDefaultRecipe(), true);
                    setSelectedMaskId(null);
                    setSelectedSpotId(null);
                    flashToast("已重置全部调色参数");
                  }}
                  aria-label="归零全部参数"
                  title="归零全部参数"
                  className="!px-2"
                >
                  <RotateCcw />
                </GlassButtonGroupItem>
              </GlassButtonGroup>
            </div>

            {/* 5 大专业工具液态透镜分段栏（调色 / 落针 P / 蒙版 K / 裁切 R / 污点 Q · 极简态自动隐藏） */}
            {workspaceMode !== "instant" && rightTab === "develop" && (
              <div
                className="border-b px-2 py-2"
                style={{ borderColor: "var(--alba-border)" }}
              >
                <AlbaGlassTabs<DarkroomToolMode>
                  aria-label="暗房专业工具"
                  size="xs"
                  fullWidth
                  value={toolMode}
                  onValueChange={activateTool}
                  options={[
                    {
                      value: "develop",
                      label: "调色",
                      icon: <SlidersHorizontal />,
                      title: "全局光影、曲线、分色、调色轮、细节与效果",
                      testId: "tool-tab-develop",
                    },
                    {
                      value: "pin",
                      label: "标点",
                      icon: <Crosshair />,
                      badge: aiPins.length,
                      title: "画面标点修图 (P)",
                      testId: "tool-tab-pin",
                    },
                    {
                      value: "mask",
                      label: "局部",
                      icon: <Layers />,
                      badge: effectiveRecipe.masks.length,
                      title: "局部调整 (K) · 选区预览 (O)",
                      testId: "tool-tab-mask",
                    },
                    {
                      value: "crop",
                      label: "裁切",
                      icon: <Crop />,
                      badge:
                        effectiveRecipe.geometry.crop.w < 0.999 ||
                        effectiveRecipe.geometry.crop.h < 0.999 ||
                        Math.abs(effectiveRecipe.geometry.straightenDeg) > 0.05
                          ? 1
                          : 0,
                      title: "交互裁切、拉直与透视校正 (R)",
                      testId: "tool-tab-crop",
                    },
                    {
                      value: "spot",
                      label: "污点",
                      icon: <Eraser />,
                      badge: effectiveRecipe.spots.length,
                      title: "实时斑点修复与仿制 (Q)",
                      testId: "tool-tab-spot",
                    },
                  ]}
                />
              </div>
            )}

            <div className="flex-1 space-y-2.5 overflow-y-auto px-3 py-2.5">
              {workspaceMode === "instant" ? (
                activeScene ? (
                  <InstantModePanel
                    photoId={activePhoto.id}
                    scene={activeScene}
                    activeRecipe={activeBranch.recipe}
                    onPreviewRecipe={(r, lbl) => {
                      if (!r) {
                        clearTransientPreview("instant-panel");
                      } else {
                        setTransientPreview("instant-panel", currentBranchScopeKey, {
                          fullRecipe: r,
                          label: lbl ?? null,
                        });
                      }
                    }}
                    onApplyRecipe={(nextRecipe, branchLabel, styleId) => {
                      if (styleId) {
                        setAdoptedStyleIds((prev) => [...prev.slice(-39), styleId]);
                      }
                      handleForkBranch(branchLabel, nextRecipe, "preset", {
                        stepReason: `应用精选风格：${branchLabel}`,
                      });
                    }}
                    onOpenCreativeOp={(opId) => {
                      setCreativeInitialOp(opId);
                      setCreativeModalOpen(true);
                    }}
                    onOpenExport={() => setExportModalOpen(true)}
                    onSwitchToPro={() => switchWorkspaceMode("pro")}
                    onOpenHyperLab={() => switchWorkspaceMode("hyperlab")}
                  />
                ) : (
                  <div className="rounded-xl border p-4 text-center text-[11px]" style={{ borderColor: "var(--alba-border)", color: "var(--alba-muted)" }}>
                    正在加载照片预览以生成精选风格…
                  </div>
                )
              ) : rightTab === "develop" ? (
                <>
                  {/* 实时直方图（常驻） */}
                  <HistogramPanel
                    stats={histogramStats}
                    showClipping={showClipping}
                    onToggleClipping={() => setShowClipping((v) => !v)}
                  />

                  {toolMode === "pin" && (
                    <div
                      className="space-y-2.5 rounded-xl border p-3 text-[11px]"
                      style={{
                        background: "var(--alba-surface)",
                        borderColor: "var(--alba-accent)",
                      }}
                    >
                      <div className="flex items-center justify-between">
                        <span className="flex items-center gap-1.5 font-semibold" style={{ color: "var(--alba-accent)" }}>
                          <Crosshair size={13} />
                          画面标点修图 ({aiPins.length})
                        </span>
                        {aiPins.length > 0 && (
                          <button
                            type="button"
                            onClick={() => {
                              setActivePins([]);
                              setSelectedPinId(null);
                            }}
                            className="text-[10px] hover:underline"
                            style={{ color: "var(--alba-muted)" }}
                          >
                            清空全部
                          </button>
                        )}
                      </div>
                      <p className="m-0 text-[10px]" style={{ color: "var(--alba-muted)" }}>
                        在画布点击标点，拖动边缘手柄或滚轮调整范围，双击删除。向 AI 助手发送需求时会自动附带这些标记位置。
                      </p>
                      {aiPins.length > 0 && (
                        <div className="space-y-1.5">
                          {aiPins.map((pin) => (
                            <div
                              key={pin.id}
                              onClick={() => setSelectedPinId(pin.id)}
                              className="space-y-1 rounded-lg border p-2"
                              style={{
                                background: "var(--alba-panel)",
                                borderColor: pin.id === selectedPinId ? "var(--alba-accent)" : "var(--alba-border)",
                              }}
                            >
                              <div className="flex items-center justify-between text-[10px]">
                                <label className="flex items-center gap-1.5 font-mono font-semibold">
                                  <input
                                    type="checkbox"
                                    checked={pin.enabled}
                                    onChange={(e) =>
                                      setActivePins((prev) =>
                                        prev.map((p) =>
                                          p.id === pin.id ? { ...p, enabled: e.target.checked } : p,
                                        ),
                                      )
                                    }
                                  />
                                  <span style={{ color: "var(--alba-accent)" }}>#{pin.index}</span>
                                  <span style={{ color: "var(--alba-muted)" }} title={`位置 (${pin.x.toFixed(2)}, ${pin.y.toFixed(2)})`}>
                                    范围 {Math.round(pin.radius * 100)}%
                                  </span>
                                </label>
                                <button
                                  type="button"
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    setActivePins((prev) => prev.filter((p) => p.id !== pin.id));
                                  }}
                                  className="text-[10px]"
                                  style={{ color: "var(--alba-danger)" }}
                                >
                                  删除
                                </button>
                              </div>
                              <input
                                type="text"
                                value={pin.note}
                                onChange={(e) =>
                                  setActivePins((prev) =>
                                    prev.map((p) =>
                                      p.id === pin.id ? { ...p, note: e.target.value } : p,
                                    ),
                                  )
                                }
                                placeholder="中文批注…"
                                className="w-full rounded border px-2 py-1 text-[10px] outline-none"
                                style={{
                                  background: "var(--alba-surface)",
                                  borderColor: "var(--alba-border)",
                                  color: "var(--alba-text)",
                                }}
                              />
                              <input
                                type="range"
                                min={0.03}
                                max={0.35}
                                step={0.01}
                                value={pin.radius}
                                onChange={(e) =>
                                  setActivePins((prev) =>
                                    prev.map((p) =>
                                      p.id === pin.id
                                        ? { ...p, radius: Number(e.target.value) }
                                        : p,
                                    ),
                                  )
                                }
                                className="h-1 w-full accent-[#e2b478]"
                              />
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  )}

                  {toolMode === "mask" && (
                    <MaskManagerPanel
                      masks={effectiveRecipe.masks}
                      selectedMaskId={selectedMaskId}
                      showMaskOverlay={showMaskOverlay}
                      onSelectMask={setSelectedMaskId}
                      onToggleMaskOverlay={() => setShowMaskOverlay((v) => !v)}
                      onChangeMasks={(nextMasks) => handlePatchRecipe({ masks: nextMasks })}
                    />
                  )}

                  {toolMode === "crop" && (
                    <CropTransformPanel
                      geometry={effectiveRecipe.geometry}
                      imageAspect={imgAspect}
                      cropMode={toolMode === "crop"}
                      onToggleCropMode={(active) => setToolMode(active ? "crop" : "develop")}
                      onChange={(nextGeom) => handlePatchRecipe({ geometry: nextGeom })}
                    />
                  )}

                  {toolMode === "spot" && (
                    <SpotHealPanel
                      spots={effectiveRecipe.spots}
                      selectedSpotId={selectedSpotId}
                      brushMode={spotBrushMode}
                      brushRadius={spotBrushRadius}
                      brushFeather={spotBrushFeather}
                      brushOpacity={spotBrushOpacity}
                      onBrushModeChange={setSpotBrushMode}
                      onBrushRadiusChange={setSpotBrushRadius}
                      onBrushFeatherChange={setSpotBrushFeather}
                      onBrushOpacityChange={setSpotBrushOpacity}
                      onSelectSpot={setSelectedSpotId}
                      onChangeSpots={(nextSpots) => handlePatchRecipe({ spots: nextSpots })}
                    />
                  )}

                  {toolMode === "develop" && (
                    <>
                      {/* 1. 基础光影与白平衡 */}
                      <AccordionSection
                        title="白平衡与基础光影"
                        modified={basicModified}
                        open={openSections.basic}
                        testId="sec-basic"
                        onToggle={() => toggleSection("basic")}
                        onReset={() =>
                          handlePatchRecipe({
                            exposureEv: 0,
                            contrast: 0,
                            highlights: 0,
                            shadows: 0,
                            whites: 0,
                            blacks: 0,
                            tempOffset: 0,
                            tintOffset: 0,
                          })
                        }
                      >
                        <DevelopSlider
                          label="色温"
                          value={effectiveRecipe.tempOffset}
                          min={-100}
                          max={100}
                          step={1}
                          trackGradient="linear-gradient(90deg, #4f86c6 0%, #7d7d84 50%, #e0a354 100%)"
                          onChange={(v) => handlePatchRecipe({ tempOffset: v })}
                        />
                        <DevelopSlider
                          label="色调"
                          value={effectiveRecipe.tintOffset}
                          min={-100}
                          max={100}
                          step={1}
                          trackGradient="linear-gradient(90deg, #4ba86a 0%, #7d7d84 50%, #c864b4 100%)"
                          onChange={(v) => handlePatchRecipe({ tintOffset: v })}
                        />
                        <DevelopSlider
                          label="曝光"
                          value={effectiveRecipe.exposureEv}
                          min={-4}
                          max={4}
                          step={0.05}
                          precision={2}
                          unit=" EV"
                          onChange={(v) => handlePatchRecipe({ exposureEv: v })}
                        />
                        <DevelopSlider
                          label="对比度"
                          value={effectiveRecipe.contrast}
                          min={-100}
                          max={100}
                          onChange={(v) => handlePatchRecipe({ contrast: v })}
                        />
                        <DevelopSlider
                          label="高光"
                          value={effectiveRecipe.highlights}
                          min={-100}
                          max={100}
                          onChange={(v) => handlePatchRecipe({ highlights: v })}
                        />
                        <DevelopSlider
                          label="阴影"
                          value={effectiveRecipe.shadows}
                          min={-100}
                          max={100}
                          onChange={(v) => handlePatchRecipe({ shadows: v })}
                        />
                        <DevelopSlider
                          label="白色色阶"
                          value={effectiveRecipe.whites}
                          min={-100}
                          max={100}
                          onChange={(v) => handlePatchRecipe({ whites: v })}
                        />
                        <DevelopSlider
                          label="黑色色阶"
                          value={effectiveRecipe.blacks}
                          min={-100}
                          max={100}
                          onChange={(v) => handlePatchRecipe({ blacks: v })}
                        />
                      </AccordionSection>

                      {/* 2. 4 通道色调曲线 */}
                      <AccordionSection
                        title="色调曲线"
                        modified={curveModified}
                        open={openSections.curve}
                        testId="sec-curve"
                        onToggle={() => toggleSection("curve")}
                        onReset={() =>
                          handlePatchRecipe({
                            toneCurve: {
                              rgb: DEFAULT_TONE_CURVE.rgb.map((p) => ({ ...p })),
                              red: DEFAULT_TONE_CURVE.red.map((p) => ({ ...p })),
                              green: DEFAULT_TONE_CURVE.green.map((p) => ({ ...p })),
                              blue: DEFAULT_TONE_CURVE.blue.map((p) => ({ ...p })),
                            },
                          })
                        }
                      >
                        <ToneCurveEditor
                          curve={effectiveRecipe.toneCurve}
                          histogram={histogramStats}
                          onChange={(nextCurve) => handlePatchRecipe({ toneCurve: nextCurve })}
                        />
                      </AccordionSection>

                      {/* 3. OkLCh 色彩与 8 色 HSL 混色器 */}
                      <AccordionSection
                        title="分色调整"
                        modified={hslModified}
                        open={openSections.hsl}
                        testId="sec-hsl"
                        onToggle={() => toggleSection("hsl")}
                        onReset={() =>
                          handlePatchRecipe({
                            vibrance: 0,
                            saturation: 0,
                            hsl: {
                              red: { ...DEFAULT_HSL.red },
                              orange: { ...DEFAULT_HSL.orange },
                              yellow: { ...DEFAULT_HSL.yellow },
                              green: { ...DEFAULT_HSL.green },
                              aqua: { ...DEFAULT_HSL.aqua },
                              blue: { ...DEFAULT_HSL.blue },
                              purple: { ...DEFAULT_HSL.purple },
                              magenta: { ...DEFAULT_HSL.magenta },
                            },
                          })
                        }
                      >
                        <DevelopSlider
                          label="自然饱和度"
                          value={effectiveRecipe.vibrance}
                          min={-100}
                          max={100}
                          onChange={(v) => handlePatchRecipe({ vibrance: v })}
                        />
                        <DevelopSlider
                          label="饱和度"
                          value={effectiveRecipe.saturation}
                          min={-100}
                          max={100}
                          onChange={(v) => handlePatchRecipe({ saturation: v })}
                        />
                        <div className="mt-2">
                          <HslMixerPanel
                            hsl={effectiveRecipe.hsl}
                            onChange={(nextHsl) => handlePatchRecipe({ hsl: nextHsl })}
                          />
                        </div>
                      </AccordionSection>

                      {/* 4. 3-Way 色彩分级色轮 */}
                      <AccordionSection
                        title="阴影·中间调·高光调色"
                        modified={gradingModified}
                        open={openSections.grading}
                        testId="sec-grading"
                        onToggle={() => toggleSection("grading")}
                        onReset={() =>
                          handlePatchRecipe({
                            colorGrading: {
                              shadows: { ...DEFAULT_COLOR_GRADING.shadows },
                              midtones: { ...DEFAULT_COLOR_GRADING.midtones },
                              highlights: { ...DEFAULT_COLOR_GRADING.highlights },
                              global: { ...DEFAULT_COLOR_GRADING.global },
                              balance: 0,
                              blending: 50,
                            },
                          })
                        }
                      >
                        <ColorGradingWheels
                          grading={effectiveRecipe.colorGrading}
                          onChange={(nextGrading) =>
                            handlePatchRecipe({ colorGrading: nextGrading })
                          }
                        />
                      </AccordionSection>

                      {/* 5. 细节、去朦胧、锐化与降噪 */}
                      <AccordionSection
                        title="细节、去雾与降噪"
                        modified={detailModified}
                        open={openSections.detail}
                        testId="sec-detail"
                        onToggle={() => toggleSection("detail")}
                        onReset={() => handlePatchRecipe({ detail: { ...DEFAULT_DETAIL } })}
                      >
                        <DevelopSlider
                          label="清晰度"
                          value={effectiveRecipe.detail.clarity}
                          min={-100}
                          max={100}
                          onChange={(v) =>
                            handlePatchRecipe({
                              detail: { ...effectiveRecipe.detail, clarity: v },
                            })
                          }
                        />
                        <DevelopSlider
                          label="质感"
                          value={effectiveRecipe.detail.texture}
                          min={-100}
                          max={100}
                          onChange={(v) =>
                            handlePatchRecipe({
                              detail: { ...effectiveRecipe.detail, texture: v },
                            })
                          }
                        />
                        <DevelopSlider
                          label="去雾"
                          value={effectiveRecipe.detail.dehaze}
                          min={-100}
                          max={100}
                          onChange={(v) =>
                            handlePatchRecipe({
                              detail: { ...effectiveRecipe.detail, dehaze: v },
                            })
                          }
                        />
                        <div
                          className="my-1.5 border-t pt-1.5"
                          style={{ borderColor: "var(--alba-border)" }}
                        >
                          <DevelopSlider
                            label="锐化"
                            value={effectiveRecipe.detail.sharpening}
                            min={0}
                            max={150}
                            onChange={(v) =>
                              handlePatchRecipe({
                                detail: { ...effectiveRecipe.detail, sharpening: v },
                              })
                            }
                          />
                          <DevelopSlider
                            label="锐化半径"
                            value={effectiveRecipe.detail.sharpenRadius}
                            min={0.5}
                            max={3.0}
                            step={0.1}
                            precision={1}
                            defaultValue={1.0}
                            unit=" px"
                            onChange={(v) =>
                              handlePatchRecipe({
                                detail: { ...effectiveRecipe.detail, sharpenRadius: v },
                              })
                            }
                          />
                          <DevelopSlider
                            label="边缘保护"
                            value={effectiveRecipe.detail.sharpenMasking}
                            min={0}
                            max={100}
                            defaultValue={20}
                            unit="%"
                            onChange={(v) =>
                              handlePatchRecipe({
                                detail: { ...effectiveRecipe.detail, sharpenMasking: v },
                              })
                            }
                          />
                        </div>
                        <div
                          className="border-t pt-1.5"
                          style={{ borderColor: "var(--alba-border)" }}
                        >
                          <DevelopSlider
                            label="亮度降噪"
                            value={effectiveRecipe.detail.denoiseLuma}
                            min={0}
                            max={100}
                            onChange={(v) =>
                              handlePatchRecipe({
                                detail: { ...effectiveRecipe.detail, denoiseLuma: v },
                              })
                            }
                          />
                          <DevelopSlider
                            label="彩色降噪"
                            value={effectiveRecipe.detail.denoiseColor}
                            min={0}
                            max={100}
                            onChange={(v) =>
                              handlePatchRecipe({
                                detail: { ...effectiveRecipe.detail, denoiseColor: v },
                              })
                            }
                          />
                        </div>
                      </AccordionSection>

                      {/* 6. 光学效果：裁切后暗角 + 银盐颗粒 */}
                      <AccordionSection
                        title="暗角与颗粒"
                        modified={effectsModified}
                        open={openSections.effects}
                        testId="sec-effects"
                        onToggle={() => toggleSection("effects")}
                        onReset={() => handlePatchRecipe({ effects: { ...DEFAULT_EFFECTS } })}
                      >
                        <DevelopSlider
                          label="暗角"
                          value={effectiveRecipe.effects.vignetteAmount}
                          min={-100}
                          max={100}
                          onChange={(v) =>
                            handlePatchRecipe({
                              effects: { ...effectiveRecipe.effects, vignetteAmount: v },
                            })
                          }
                        />
                        <DevelopSlider
                          label="暗角中点"
                          value={effectiveRecipe.effects.vignetteMidpoint}
                          min={0}
                          max={100}
                          defaultValue={50}
                          onChange={(v) =>
                            handlePatchRecipe({
                              effects: { ...effectiveRecipe.effects, vignetteMidpoint: v },
                            })
                          }
                        />
                        <DevelopSlider
                          label="暗角圆度"
                          value={effectiveRecipe.effects.vignetteRoundness}
                          min={-100}
                          max={100}
                          onChange={(v) =>
                            handlePatchRecipe({
                              effects: { ...effectiveRecipe.effects, vignetteRoundness: v },
                            })
                          }
                        />
                        <DevelopSlider
                          label="暗角羽化"
                          value={effectiveRecipe.effects.vignetteFeather}
                          min={0}
                          max={100}
                          defaultValue={50}
                          onChange={(v) =>
                            handlePatchRecipe({
                              effects: { ...effectiveRecipe.effects, vignetteFeather: v },
                            })
                          }
                        />
                        <div
                          className="mt-1.5 border-t pt-1.5"
                          style={{ borderColor: "var(--alba-border)" }}
                        >
                          <DevelopSlider
                            label="颗粒强度"
                            value={effectiveRecipe.effects.grainAmount}
                            min={0}
                            max={100}
                            onChange={(v) =>
                              handlePatchRecipe({
                                effects: { ...effectiveRecipe.effects, grainAmount: v },
                              })
                            }
                          />
                          <DevelopSlider
                            label="颗粒大小"
                            value={effectiveRecipe.effects.grainSize}
                            min={1}
                            max={100}
                            defaultValue={35}
                            onChange={(v) =>
                              handlePatchRecipe({
                                effects: { ...effectiveRecipe.effects, grainSize: v },
                              })
                            }
                          />
                          <DevelopSlider
                            label="粗糙度"
                            value={effectiveRecipe.effects.grainRoughness}
                            min={0}
                            max={100}
                            defaultValue={50}
                            onChange={(v) =>
                              handlePatchRecipe({
                                effects: { ...effectiveRecipe.effects, grainRoughness: v },
                              })
                            }
                          />
                        </div>
                      </AccordionSection>

                      {/* 7. 末端色调映射 & 3D LUT */}
                      <AccordionSection
                        title="色调映射与风格滤镜"
                        badge={
                          effectiveRecipe.toneMapper === "agx"
                            ? "自然高光"
                            : effectiveRecipe.toneMapper === "sigmoid"
                              ? "胶片反差"
                              : effectiveRecipe.toneMapper === "filmic"
                                ? "电影质感"
                                : "原片直出"
                        }
                        modified={lookModified}
                        open={openSections.look}
                        testId="sec-look"
                        onToggle={() => toggleSection("look")}
                        onReset={() =>
                          handlePatchRecipe({
                            toneMapper: "agx",
                            lutId: "none",
                            lutStrength: 0,
                          })
                        }
                      >
                        <div className="mb-2.5">
                          <div className="mb-1.5 text-[10px]" style={{ color: "var(--alba-muted)" }}>
                            色调映射风格
                          </div>
                          <div
                            role="radiogroup"
                            aria-label="色调映射风格"
                            className="grid grid-cols-2 gap-1"
                          >
                            {(
                              [
                                { value: "agx", label: "自然高光（柔和）" },
                                { value: "sigmoid", label: "胶片反差（均衡）" },
                                { value: "filmic", label: "电影质感（浓郁）" },
                                { value: "neutral", label: "原片直出（中性）" },
                              ] as Array<{ value: ToneMapperMode; label: string }>
                            ).map((opt) => {
                              const selected = effectiveRecipe.toneMapper === opt.value;
                              return (
                                <button
                                  key={opt.value}
                                  type="button"
                                  role="radio"
                                  aria-checked={selected}
                                  onClick={() => handlePatchRecipe({ toneMapper: opt.value })}
                                  className="rounded-lg border px-2 py-1 text-center text-[10px] font-medium whitespace-nowrap transition-colors"
                                  style={{
                                    background: selected
                                      ? "var(--alba-accent-soft)"
                                      : "var(--alba-surface)",
                                    borderColor: selected
                                      ? "var(--alba-accent)"
                                      : "var(--alba-border)",
                                    color: selected ? "var(--alba-accent)" : "var(--alba-muted)",
                                  }}
                                >
                                  {opt.label}
                                </button>
                              );
                            })}
                          </div>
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
                          <option value="none">无风格滤镜（原色）</option>
                          <option value="alpine-dawn">晨曦雪峰</option>
                          <option value="kodak-2383">经典电影印片 (2383)</option>
                          <option value="classic-chrome">纪实低饱和</option>
                          <option value="velvia-deep">浓郁风光反转片</option>
                          <option value="leica-mono">银盐黑白</option>
                        </select>
                        <DevelopSlider
                          label="滤镜强度"
                          value={effectiveRecipe.lutStrength}
                          min={0}
                          max={100}
                          unit="%"
                          onChange={(v) => handlePatchRecipe({ lutStrength: v })}
                        />
                      </AccordionSection>
                    </>
                  )}
                </>
              ) : (
                <OpticalGeneMap
                  compact
                  presets={presets}
                  currentRecipe={activeBranch.recipe}
                  onPreviewDelta={(d, lbl) => {
                    if (!d) {
                      clearTransientPreview("right-presets");
                    } else {
                      setTransientPreview("right-presets", currentBranchScopeKey, {
                        delta: d,
                        label: lbl ?? null,
                      });
                    }
                  }}
                  onApplyPreset={(preset) => {
                    commitRecipe(
                      (prev) => normalizeRecipe({ ...prev, ...preset.delta }),
                      true,
                      { label: `预设 · ${preset.name}`, author: "preset" },
                    );
                    clearTransientPreview();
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
                  onImportPresetsFolder={handleImportPresetsFolder}
                />
              )}
            </div>
          </aside>
        )}

        {/* ── 最右侧可折叠「AI 助手」抽屉（预设风格库独立视图下自动让位以保证预览画布 ≥ 55% 宽度） ── */}
        <AiCollaboratorDrawer
          open={aiDrawerOpen && viewMode !== "genemap"}
          activePhotoName={activePhoto.filename}
          activePhotoPath={activePhoto.filePath}
          isDemoPhoto={!activePhoto.filePath}
          config={llmConfig}
          steps={aiSteps}
          storyboardIndex={storyboardIndex}
          pins={aiPins}
          pinModeActive={toolMode === "pin"}
          selectedPinId={selectedPinId}
          chat={aiChat}
          branches={activePhoto.branches}
          activeBranchId={activePhoto.activeBranchId}
          batchJobs={batchJobs}
          sandbox={sandbox}
          generatingImage={generatingCodexImage}
          onClose={() => setAiDrawerOpen(false)}
          onConfigChange={setLlmConfig}
          onToggleStep={(stepId) => {
            const next = aiSteps.map((s) =>
              s.id === stepId ? { ...s, enabled: !s.enabled } : s,
            );
            applyStepsToActiveRecipe(next, storyboardIndex);
          }}
          onStepStrengthChange={(stepId, strength) => {
            const next = aiSteps.map((s) =>
              s.id === stepId ? { ...s, strength } : s,
            );
            applyStepsToActiveRecipe(next, storyboardIndex, false);
          }}
          onStoryboardIndexChange={handleStoryboardIndexChange}
          onForkAtStoryboardStep={handleForkAtStoryboardStep}
          onGenerateDemoStoryboard={
            !activePhoto.filePath
              ? () => {
                  const key = activeBranchKeyRef.current;
                  setStoryBaseByBranch((prev) => ({ ...prev, [key]: cloneDefaultRecipe() }));
                  applyStepsToActiveRecipe(
                    DEMO_SAMPLE_STORYBOARD_STEPS.map((s) => ({ ...s })),
                    DEMO_SAMPLE_STORYBOARD_STEPS.length,
                    true,
                  );
                  flashToast("已生成 4 步示例修图步骤（仅演示图）");
                }
              : undefined
          }
          onTogglePinMode={() => activateTool("pin")}
          onSelectPin={(pinId) => {
            setSelectedPinId(pinId);
            if (toolMode !== "pin") activateTool("pin");
          }}
          onDeletePin={(pinId) => {
            setActivePins((prev) => prev.filter((p) => p.id !== pinId));
            setSelectedPinId((cur) => (cur === pinId ? null : cur));
          }}
          onClearPins={() => {
            setActivePins([]);
            setSelectedPinId(null);
            flashToast("已清空全部画面标点");
          }}
          onSendPrompt={handleSendAiPrompt}
          onGenerateCodexImage={handleGenerateCodexImage}
          onAddImageToStudio={(filePath) => {
            const extras = activePhoto.filePath
              ? [activePhoto.filePath, filePath]
              : [filePath];
            setStudioExtraPaths(Array.from(new Set(extras)));
            setCreativeInitialOp("super_fusion");
            setCreativeModalOpen(true);
            flashToast("已将生成图片添加到拼图工坊「AI 改图超清还原」");
          }}
          onCopyFilePath={(filePath) => {
            void navigator.clipboard
              ?.writeText(filePath)
              .then(() => flashToast("已复制文件路径"))
              .catch(() => flashToast(`文件路径：${filePath}`));
          }}
          onSelectBranch={(branchId) => {
            flushPendingEditsAndWal();
            setBakedPreview(null);
            const updatedPhotos = photosRef.current.map((p) =>
              p.id === activePhoto.id ? { ...p, activeBranchId: branchId } : p,
            );
            photosRef.current = updatedPhotos;
            const ap = updatedPhotos.find((p) => p.id === activePhoto.id);
            const ab = ap?.branches.find((b) => b.id === branchId);
            if (ap && ab) {
              activePhotoRef.current = ap;
              activeBranchRef.current = ab;
              activeRecipeRef.current = ab.recipe;
              activeBranchKeyRef.current = `${ap.id}::${ab.id}`;
              const nextBKey = activeBranchKeyRef.current;
              const storedIdx = storyIndexByBranchRef.current[nextBKey];
              if (typeof storedIdx === "number") {
                const clamped = clampStoryboardIndex(storedIdx, (storyStepsByBranchRef.current[nextBKey] ?? []).length);
                if (clamped !== storedIdx) {
                  const nextIdxMap = { ...storyIndexByBranchRef.current, [nextBKey]: clamped };
                  storyIndexByBranchRef.current = nextIdxMap;
                  setStoryIndexByBranch(nextIdxMap);
                }
              }
            }
            setPhotos(updatedPhotos);
          }}
          onForkBranch={(label) => handleForkBranch(label)}
          onToggleJobStatus={async (jobId) => {
            const target = batchJobs.find((j) => j.id === jobId);
            if (!target) return;
            if (albaBridge.isDesktop()) {
              if (target.status === "running") {
                try {
                  await albaBridge.cancelBatchJob(jobId);
                  const refreshed = await albaBridge.listBatchJobs();
                  setBatchJobs(refreshed.map(mapBatchJobDto));
                  flashToast(`已请求暂停/取消任务：${target.batchName}`);
                } catch (e) {
                  flashToast(`暂停任务失败：${String(e)}`);
                }
              } else {
                const res = await albaBridge.resumeBatchJob(jobId);
                if (res.ok) {
                  setBatchJobs((jobs) =>
                    jobs.map((j) => (j.id === jobId ? mapBatchJobDto(res.data) : j)),
                  );
                  flashToast(`已继续执行任务：${target.batchName}`);
                } else {
                  flashToast(`继续执行失败：${res.error}`);
                }
              }
              return;
            }
            setBatchJobs((jobs) =>
              jobs.map((j) =>
                j.id === jobId
                  ? { ...j, status: j.status === "running" ? "paused" : "running" }
                  : j,
              ),
            );
          }}
          onAddBatchJob={async (name, goal) => {
            if (albaBridge.isDesktop()) {
              let folder = activePhoto.filePath
                ? activePhoto.filePath.replace(/[\\/][^\\/]+$/, "")
                : null;
              if (!folder) {
                try {
                  folder = await albaBridge.pickRawFolder();
                } catch {
                  folder = null;
                }
              }
              if (!folder) {
                flashToast("请先选择需要后台批量处理的照片文件夹");
                return;
              }
              flashToast(`正在提交后台批量处理任务：${name} …`);
              void albaBridge
                .enqueueBackgroundBatch(folder, name, goal, llmConfig, 2)
                .then((job) => {
                  setBatchJobs((jobs) => [mapBatchJobDto(job), ...jobs.filter((x) => x.id !== job.id)]);
                  flashToast(`后台批量处理已启动（共 ${job.total_photos} 张，支持中断后续跑）`);
                })
                .catch((e) => flashToast(`提交后台批量处理失败：${String(e)}`));
              return;
            }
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
            flashToast(`已加入后台批量处理队列：${name}`);
          }}
          onSandboxChange={(next) => {
            setSandbox(next);
            flashToast(
              next.sandboxEnabled
                ? "已开启试调模式：本次调整不记录个人偏好"
                : "已关闭试调模式：恢复按个人偏好推荐",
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

      {/* Ctrl+E 专业成片导出弹窗（显式提交当前分支已提交配方 + 光学 + AiProgram，严禁混入临时悬停预览） */}
      <ExportDialogModal
        open={exportModalOpen}
        photo={activePhoto}
        defaultFolder={recentFolders[0] ?? null}
        branchId={activeBranch.id}
        branchLabel={activeBranch.label}
        recipe={activeBranch.recipe}
        opticalLab={activeOpticalLab}
        aiProgram={activeAiProgram}
        sceneWidth={activeScene?.width ?? 1600}
        sceneHeight={activeScene?.height ?? 1066}
        onClose={() => setExportModalOpen(false)}
        onExportCanvasBlob={async (mimeType, quality, maxLongEdge) => {
          if (!canvasExporterRef.current) return null;
          return canvasExporterRef.current(mimeType, quality, maxLongEdge);
        }}
        onToast={flashToast}
      />

      {/* 自动更新、DX12 着色器校验与一键反馈弹窗 */}
      <FeedbackUpdaterModal
        open={feedbackOpen}
        telemetry={telemetry}
        recipe={activeBranch.recipe}
        onClose={() => setFeedbackOpen(false)}
      />

      {/* 多端协同 · Android / iPhone 随手分享与配对弹窗 */}
      <MobileSyncModal open={syncModalOpen} onClose={() => setSyncModalOpen(false)} />

      {/* 4 阶纯 Rust 创意拼图与多图融合工坊弹窗 */}
      <CreativeStudioModal
        open={creativeModalOpen}
        photos={photos}
        initialSelectedIds={selectedGalleryIds}
        initialOpId={creativeInitialOp}
        extraInitialPaths={studioExtraPaths}
        defaultCodexImageModel={llmConfig.codexImageModel || INITIAL_LLM_CONFIG.codexImageModel}
        onCodexImageModelChange={(model) =>
          setLlmConfig((c) => ({ ...c, codexImageModel: model }))
        }
        onClose={() => setCreativeModalOpen(false)}
        onToast={flashToast}
      />

      {/* HyperLab 5 页签旗舰实验室弹窗（真实 RAW 未就绪时绝不回退合成演示图！） */}
      <HyperLabModal
        open={hyperLabOpen}
        scene={activeScene}
        activePhoto={activePhoto}
        photos={photos}
        activeRecipe={activeBranch.recipe}
        opticalLab={activeOpticalLab}
        aiProgram={activeAiProgram}
        adoptedStyleIds={adoptedStyleIds}
        userTasteVotes={userTasteVotes}
        onRetryLoadScene={() => retryLoadAssetScene(activePhoto.id, activePhoto.filePath)}
        onAdoptStyle={(styleId) =>
          setAdoptedStyleIds((prev) => [...prev.slice(-39), styleId])
        }
        onClose={() => {
          setHyperLabOpen(false);
          setWorkspaceMode((m) => (m === "hyperlab" ? "pro" : m));
        }}
        onApplyRecipe={(nextRecipe, branchLabel, extra) => {
          handleForkBranch(branchLabel, nextRecipe, "preset", {
            opticalLab: extra?.opticalLab,
            aiProgram: extra?.aiProgram,
            stepReason: extra?.stepReason,
          });
        }}
        onUpdateOpticalLab={handleUpdateBranchOpticalLab}
        onUpdateAiProgram={handleUpdateBranchAiProgram}
        onShowBakedPreview={(dataUrl, label) => {
          setViewMode("darkroom");
          setBakedPreview({ photoId: activePhoto.id, url: dataUrl, label });
          flashToast("已在主画布显示高精度效果预览（拖动任意滑块可返回实时编辑）");
        }}
        onToast={flashToast}
      />
    </div>
  );
};

export default App;
