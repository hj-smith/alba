import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Aperture,
  CheckCircle2,
  Cpu,
  Dna,
  Download,
  Eye,
  Film,
  FlaskConical,
  FolderOpen,
  GitMerge,
  ImagePlus,
  Layers,
  Play,
  Radio,
  RotateCcw,
  Sparkles,
  Square,
  Upload,
  Wand2,
  X,
} from "lucide-react";
import {
  loadImageUrlAsScene,
  type GeneratedScene,
} from "../canvas/syntheticAssets";
import {
  buildSixLookVariants,
  crossbreedRecipes3Axis,
  renderRecipeThumbnailCached,
  reverseGradeFromPixels,
} from "../lib/recipePreviewRenderer";
import {
  buildCanonicalAlbaFlowV2,
  computePersonalTasteProfile,
  parseAlbaFlowPackage,
  rankLookVariantsWithExploration,
  recipeToSixAxes,
  type UserTasteVote,
} from "../lib/storyboardEngine";
import { useAccessibleModal } from "../lib/useAccessibleModal";
import {
  albaBridge,
  type AiProgramPreviewDto,
  type HeteroBatchSummaryDto,
  type MasterLabCurateStoryDto,
  type MasterLabSeriesContinuityDto,
  type MasterLabWatchStatusDto,
  type WorkflowRunOutputDto,
} from "../lib/tauriBridge";
import { AlbaGlassTabs } from "./AlbaGlassPrimitives";
import {
  cloneDefaultRecipe,
  hasActiveOpticalLab,
  normalizeOpticalLab,
  normalizeRecipe,
  type AiProgramSpec,
  type BokehApertureShape,
  type DevelopRecipe,
  type FilmStockPresetId,
  type OpticalLabConfig,
  type PhotoAsset,
  type VirtualLightSpec,
} from "../types/alba";

export interface HyperLabModalProps {
  open: boolean;
  scene: GeneratedScene | null;
  activePhoto: PhotoAsset;
  photos: PhotoAsset[];
  activeRecipe: DevelopRecipe;
  opticalLab: OpticalLabConfig;
  aiProgram: AiProgramSpec;
  adoptedStyleIds?: string[];
  userTasteVotes?: Record<string, UserTasteVote>;
  onAdoptStyle?: (styleId: string) => void;
  onRetryLoadScene?: () => void;
  onClose: () => void;
  onApplyRecipe: (
    recipe: DevelopRecipe,
    branchLabel: string,
    extra?: { opticalLab?: OpticalLabConfig; aiProgram?: AiProgramSpec; stepReason?: string },
  ) => void;
  onUpdateOpticalLab: (next: OpticalLabConfig) => void;
  onUpdateAiProgram: (next: AiProgramSpec) => void;
  onShowBakedPreview?: (dataUrl: string, label: string) => void;
  onToast: (msg: string) => void;
}

type LabTabId = "looks" | "optical" | "aiprogram" | "batch" | "dna";
type DnaSceneContext = "landscape" | "portrait" | "night" | "street";

const PERSONAS = [
  {
    id: "commercial",
    name: "商业通透",
    warmth: 0.1,
    contrast: 0.2,
    atmosphere: 0.15,
    summary: "准确白平衡 + 高光保护 + 干净反差",
    radar: [0.68, 0.72, 0.56, 0.62, 0.28, 0.84] as [number, number, number, number, number, number],
  },
  {
    id: "film-art",
    name: "胶片艺术",
    warmth: 0.25,
    contrast: -0.1,
    atmosphere: 0.65,
    summary: "柔和胶片过渡 + 空气感柔光 + 细颗粒",
    radar: [0.58, 0.52, 0.76, 0.68, 0.82, 0.46] as [number, number, number, number, number, number],
  },
  {
    id: "editorial",
    name: "高对比纪实",
    warmth: -0.15,
    contrast: 0.55,
    atmosphere: 0.35,
    summary: "冷峻暗调层次 + 硬朗质感 + 强戏剧光影",
    radar: [0.42, 0.9, 0.32, 0.48, 0.4, 0.88] as [number, number, number, number, number, number],
  },
  {
    id: "sandbox",
    name: "自由探索模式",
    warmth: 0.0,
    contrast: 0.0,
    atmosphere: 0.85,
    summary: "不参考历史偏好，推荐更多元的新风格",
    radar: [0.6, 0.64, 0.6, 0.8, 0.88, 0.64] as [number, number, number, number, number, number],
  },
];

const DNA_SCENE_OFFSETS: Record<DnaSceneContext, { label: string; delta: [number, number, number, number, number, number] }> = {
  landscape: { label: "风光", delta: [0.04, 0.06, 0.03, 0.08, 0.03, 0.07] },
  portrait: { label: "人像", delta: [0.06, -0.08, 0.08, -0.05, 0.1, -0.1] },
  night: { label: "夜景", delta: [-0.08, 0.1, -0.14, 0.06, 0.1, 0.03] },
  street: { label: "扫街", delta: [-0.03, 0.1, -0.03, -0.06, -0.05, 0.1] },
};

const RADAR_AXES = [
  "曝光倾向",
  "影调反差",
  "冷暖色温",
  "色彩张力",
  "大气柔晕",
  "质感锐度",
];

const FILM_STOCKS: Array<{
  id: FilmStockPresetId;
  name: string;
  iso: string;
  desc: string;
  config: Partial<OpticalLabConfig>;
  recipeHint: Partial<DevelopRecipe>;
}> = [
  {
    id: "portra-400",
    name: "Portra 400",
    iso: "ISO 400 · 暖润负片",
    desc: "宽容度极高、肤色柔润、细腻微颗粒与温和过渡",
    config: {
      hdR: { toe: 26, contrast: 0.96, shoulder: 44 },
      hdG: { toe: 24, contrast: 0.94, shoulder: 42 },
      hdB: { toe: 28, contrast: 0.9, shoulder: 46 },
      dirInhibition: 34,
    },
    recipeHint: { exposureEv: 0.2, contrast: -8, highlights: -32, shadows: 34, tempOffset: 10, tintOffset: 3, vibrance: 12, toneMapper: "filmic", lutId: "alpine-dawn", lutStrength: 34 },
  },
  {
    id: "velvia-50",
    name: "Velvia 50",
    iso: "ISO 50 · 浓郁反转片",
    desc: "高反差深沉暗部、极具张力的自然风光饱和度",
    config: {
      hdR: { toe: 14, contrast: 1.38, shoulder: 22 },
      hdG: { toe: 12, contrast: 1.35, shoulder: 20 },
      hdB: { toe: 16, contrast: 1.32, shoulder: 24 },
      dirInhibition: 58,
    },
    recipeHint: { contrast: 30, highlights: -26, blacks: -12, vibrance: 34, saturation: 12, toneMapper: "agx", lutId: "velvia-deep", lutStrength: 62 },
  },
  {
    id: "cinestill-800t",
    name: "CineStill 800T",
    iso: "ISO 800 · 钨丝电影卷",
    desc: "去碳层高光红晕、冷青暗调与霓虹高光爆发感",
    config: {
      hdR: { toe: 20, contrast: 1.16, shoulder: 32 },
      hdG: { toe: 22, contrast: 1.12, shoulder: 36 },
      hdB: { toe: 30, contrast: 1.08, shoulder: 28 },
      dirInhibition: 42,
    },
    recipeHint: { contrast: 22, highlights: -30, shadows: 26, tempOffset: -18, tintOffset: 4, vibrance: 20, toneMapper: "filmic", lutId: "kodak-2383", lutStrength: 66 },
  },
  {
    id: "ilford-hp5",
    name: "Ilford HP5",
    iso: "ISO 400 · 银盐黑白",
    desc: "经典全色黑白胶片、丰富中间调灰阶与细腻银盐质感",
    config: {
      hdR: { toe: 18, contrast: 1.24, shoulder: 38 },
      hdG: { toe: 18, contrast: 1.24, shoulder: 38 },
      hdB: { toe: 18, contrast: 1.24, shoulder: 38 },
      dirInhibition: 18,
    },
    recipeHint: { contrast: 32, highlights: -22, shadows: 18, blacks: -10, saturation: -100, toneMapper: "agx", lutId: "leica-mono", lutStrength: 88 },
  },
  {
    id: "alba-dawn-200",
    name: "Alba Dawn 200",
    iso: "ISO 200 · 晨曦定制胶片",
    desc: "金暖高光过渡 + 冷清阴影分离",
    config: {
      hdR: { toe: 22, contrast: 1.08, shoulder: 40 },
      hdG: { toe: 20, contrast: 1.04, shoulder: 36 },
      hdB: { toe: 24, contrast: 0.98, shoulder: 38 },
      dirInhibition: 30,
    },
    recipeHint: { exposureEv: 0.22, contrast: 14, highlights: -44, shadows: 34, tempOffset: 12, vibrance: 20, toneMapper: "agx", lutId: "alpine-dawn", lutStrength: 46 },
  },
];

const PIXEL_VM_TEMPLATES: Array<{
  id: string;
  label: string;
  space: "Rgb" | "OkLab";
  opacity: number;
  delta: [unknown, unknown, unknown];
}> = [
  {
    id: "cyanotype",
    label: "蓝晒氰版",
    space: "Rgb",
    opacity: 0.85,
    delta: [
      ["Sub", ["Mul", "L", 0.14], "R"],
      ["Sub", ["Mul", "L", 0.42], "G"],
      ["Sub", ["Mul", "L", 0.78], "B"],
    ],
  },
  {
    id: "infrared",
    label: "红外风光",
    space: "Rgb",
    opacity: 0.78,
    delta: [
      ["Mul", ["Sub", "G", "B"], 0.65],
      ["Mul", ["Sub", "R", "G"], -0.25],
      ["Mul", ["Sub", "B", "G"], 0.35],
    ],
  },
  {
    id: "teal-orange",
    label: "电影双色",
    space: "OkLab",
    opacity: 0.75,
    delta: [
      0,
      ["Mul", ["Sub", "L", 0.45], 0.08],
      ["Mul", ["Sub", "L", 0.48], 0.12],
    ],
  },
  {
    id: "filmic-lift",
    label: "胶片提亮",
    space: "OkLab",
    opacity: 0.8,
    delta: [
      ["Mul", ["Sub", 0.18, ["Min", "L", 0.18]], 0.32],
      0.008,
      ["Mul", ["Smoothstep", 0.55, 0.95, "L"], 0.025],
    ],
  },
];

interface ReverseGradeState {
  recipe: DevelopRecipe;
  paletteHex: string[];
  summary: string;
  paired: boolean;
  deltaEOk: number | null;
  baselineDeltaE: number | null;
  hasCurve: boolean;
  hasHsl: boolean;
  stale?: boolean;
}

/**
 * 轻量外壳组件（彻底消灭 React #310 违规与关闭态 6+1 缩略图 CPU/内存浪费）：
 * 关闭态直接返回 null，不执行任何 Hook 或画布缩略图计算。
 */
export const HyperLabModal: React.FC<HyperLabModalProps> = (props) => {
  if (!props.open) return null;
  return <HyperLabModalBody {...props} />;
};

const HyperLabModalBody: React.FC<HyperLabModalProps> = ({
  scene,
  activePhoto,
  photos,
  activeRecipe,
  opticalLab: rawOpticalLab,
  aiProgram,
  adoptedStyleIds = [],
  userTasteVotes,
  onAdoptStyle,
  onRetryLoadScene,
  onClose,
  onApplyRecipe,
  onUpdateOpticalLab,
  onUpdateAiProgram,
  onShowBakedPreview,
  onToast,
}) => {
  const dialogRef = useAccessibleModal(true, onClose);
  const backdropMouseDownRef = useRef(false);
  const opticalLab = useMemo(() => normalizeOpticalLab(rawOpticalLab), [rawOpticalLab]);
  const [tab, setTab] = useState<LabTabId>("looks");
  const isRealSceneMissing = Boolean(activePhoto.filePath) && !scene;

  // ── 个人美学品味与反茧房探索比例（真实接入 Tab 1 排序与 Tab 5 雷达） ──
  const [dnaScene, setDnaScene] = useState<DnaSceneContext>("landscape");
  const [explorationRate, setExplorationRate] = useState(25);
  const [activePersona, setActivePersona] = useState(PERSONAS[1].id);
  const persona = PERSONAS.find((p) => p.id === activePersona) ?? PERSONAS[0];

  const personalTaste = useMemo(
    () => computePersonalTasteProfile(photos, adoptedStyleIds, userTasteVotes),
    [photos, adoptedStyleIds, userTasteVotes],
  );

  // ── Tab 1: 6 流派真缩略图 + 3 轴基因杂交 + 参考图逆向拆解 ──
  const baseVariants = useMemo(() => buildSixLookVariants(cloneDefaultRecipe()), []);
  const rankedVariants = useMemo(
    () => rankLookVariantsWithExploration(baseVariants, personalTaste, explorationRate),
    [baseVariants, personalTaste, explorationRate],
  );

  const renderedLookThumbs = useMemo(
    () =>
      rankedVariants.map((v) => ({
        ...v,
        thumbUrl: scene ? renderRecipeThumbnailCached(activePhoto.id, scene, v.recipe, 360) : null,
      })),
    [activePhoto.id, scene, rankedVariants],
  );

  const [parentA, setParentA] = useState(baseVariants[0].id);
  const [parentB, setParentB] = useState(baseVariants[1].id);
  const [toneMixA, setToneMixA] = useState(65);
  const [colorMixA, setColorMixA] = useState(35);
  const [detailMixA, setDetailMixA] = useState(50);

  const varA = baseVariants.find((v) => v.id === parentA) ?? baseVariants[0];
  const varB = baseVariants.find((v) => v.id === parentB) ?? baseVariants[1];
  const hybridRecipe = useMemo(
    () =>
      crossbreedRecipes3Axis(
        varA.recipe,
        varB.recipe,
        toneMixA / 100,
        colorMixA / 100,
        detailMixA / 100,
      ),
    [varA.recipe, varB.recipe, toneMixA, colorMixA, detailMixA],
  );
  const hybridThumb = useMemo(
    () => (scene ? renderRecipeThumbnailCached(activePhoto.id, scene, hybridRecipe, 360) : null),
    [activePhoto.id, scene, hybridRecipe],
  );

  // 参考图深度逆向拆解（零虚构错误态）
  const [refImageName, setRefImageName] = useState<string | null>(null);
  const [lastRefPath, setLastRefPath] = useState<string | null>(null);
  const [refPreviewUrl, setRefPreviewUrl] = useState<string | null>(null);
  const [reverseBusy, setReverseBusy] = useState(false);
  const [reverseError, setReverseError] = useState<string | null>(null);
  const [reverseResult, setReverseResult] = useState<ReverseGradeState | null>(null);

  // ── Tab 2: 光学物理与 3 层银盐胶片 ──
  const [opticalBusy, setOpticalBusy] = useState(false);
  const [opticalPreviewUrl, setOpticalPreviewUrl] = useState<string | null>(null);
  const [opticalPreviewStale, setOpticalPreviewStale] = useState(false);
  const [opticalNote, setOpticalNote] = useState<string | null>(null);
  const [opticalError, setOpticalError] = useState<string | null>(null);

  // ── Tab 3: 超人类 AiProgram 实验草稿（从当前分支现有节点真实初始化 + 脏字段追踪，无改动应用 100% 深相等） ──
  const dirtyAiFieldsRef = useRef<Set<string>>(new Set());
  const markAiDirty = (field: string) => {
    dirtyAiFieldsRef.current.add(field);
  };
  const existingSun = useMemo(() => {
    const l = aiProgram.rig?.lights.find((x): x is Extract<VirtualLightSpec, { DirectionalSun: unknown }> => "DirectionalSun" in x);
    return l?.DirectionalSun ?? null;
  }, [aiProgram.rig]);
  const existingPoint = useMemo(() => {
    const l = aiProgram.rig?.lights.find((x): x is Extract<VirtualLightSpec, { PointLight: unknown }> => "PointLight" in x);
    return l?.PointLight ?? null;
  }, [aiProgram.rig]);
  const existingSunbeam = useMemo(() => {
    const l = aiProgram.rig?.lights.find((x): x is Extract<VirtualLightSpec, { VolumetricSunbeam: unknown }> => "VolumetricSunbeam" in x);
    return l?.VolumetricSunbeam ?? null;
  }, [aiProgram.rig]);

  const hasExistingRig = Boolean(aiProgram.rig && aiProgram.rig.lights.length > 0);
  const [enableSun, setEnableSun] = useState(() => Boolean(existingSun));
  const [sunAzimuth, setSunAzimuth] = useState(() => {
    if (!existingSun) return 35;
    const deg = Math.round((Math.atan2(existingSun.direction[1], existingSun.direction[0]) * 180) / Math.PI);
    return Number.isFinite(deg) ? deg : 35;
  });
  const [sunIntensity, setSunIntensity] = useState(() => {
    if (!existingSun) return 0.45;
    const est = Math.max(existingSun.color[0], existingSun.color[1], existingSun.color[2]) / 1.15;
    return Number(Math.max(0.05, Math.min(1.5, Number.isFinite(est) ? est : 0.45)).toFixed(2));
  });
  const [enablePoint, setEnablePoint] = useState(() => Boolean(existingPoint));
  const [pointX, setPointX] = useState(() => (existingPoint ? existingPoint.position[0] : 0.62));
  const [pointY, setPointY] = useState(() => (existingPoint ? existingPoint.position[1] : 0.35));
  const [enableSunbeam, setEnableSunbeam] = useState(() => Boolean(existingSunbeam));
  const [beamDecay, setBeamDecay] = useState(() => (existingSunbeam ? existingSunbeam.decay : 1.4));
  const [beamSteps, setBeamSteps] = useState(() => (existingSunbeam ? existingSunbeam.steps : 16));
  const [enableRim, setEnableRim] = useState(() =>
    hasExistingRig ? Boolean(aiProgram.rig?.lights.some((l) => "RimLight" in l)) : false,
  );
  const [rigRelief, setRigRelief] = useState(aiProgram.rig?.relief ?? 3.2);

  const [enableFog, setEnableFog] = useState(() => Boolean(aiProgram.optics?.fog));
  const [fogDensity, setFogDensity] = useState(aiProgram.optics?.fog?.density ?? 0.32);
  const [fogVertical, setFogVertical] = useState(aiProgram.optics?.fog?.vertical ?? 0.45);
  const [enableHalation, setEnableHalation] = useState(() => Boolean(aiProgram.optics?.halation));
  const [halationAmt, setHalationAmt] = useState(aiProgram.optics?.halation?.amount ?? 0.42);
  const [halationThresh, setHalationThresh] = useState(aiProgram.optics?.halation?.threshold ?? 0.72);
  const [enableBloom, setEnableBloom] = useState(() => Boolean(aiProgram.optics?.bloom));
  const [bloomAmt, setBloomAmt] = useState(aiProgram.optics?.bloom?.amount ?? 0.28);
  const [bloomSigma, setBloomSigma] = useState(aiProgram.optics?.bloom?.sigma_px ?? 14);

  const [enableSculpt, setEnableSculpt] = useState(() => Boolean(aiProgram.sculpt));
  const [waveletGains, setWaveletGains] = useState<[number, number, number, number, number]>(
    aiProgram.sculpt?.gains ?? [1.12, 1.08, 1.04, 1.0, 1.06],
  );
  const [waveletEdgeSigma, setWaveletEdgeSigma] = useState(aiProgram.sculpt?.edge_sigma ?? 0.15);

  const [enablePixelVm, setEnablePixelVm] = useState(() => Boolean(aiProgram.pixels));
  const [vmSpace, setVmSpace] = useState<"Rgb" | "OkLab">(aiProgram.pixels?.space ?? "OkLab");
  const [vmOpacity, setVmOpacity] = useState(aiProgram.pixels?.opacity ?? 0.75);
  const [vmJsonText, setVmJsonText] = useState(
    JSON.stringify(aiProgram.pixels?.delta ?? PIXEL_VM_TEMPLATES[2].delta, null, 2),
  );
  const [showVmAst, setShowVmAst] = useState(false);
  const [vmError, setVmError] = useState<string | null>(null);
  const [aiSaveSidecar, setAiSaveSidecar] = useState(false);
  const [aiProgBusy, setAiProgBusy] = useState(false);
  const [aiProgResult, setAiProgResult] = useState<(AiProgramPreviewDto & { stale?: boolean }) | null>(null);
  const [aiProgError, setAiProgError] = useState<string | null>(null);

  // ── Tab 4: 千图千面 + 系列连续性 + 自动策展 + 联机监控暗房 ──
  const [batchFolder, setBatchFolder] = useState("");
  const [batchOutDir, setBatchOutDir] = useState("");
  const [diversity, setDiversity] = useState(0.85);
  const [batchTrialLimit16, setBatchTrialLimit16] = useState(false);
  const [batchBusy, setBatchBusy] = useState(false);
  const [batchResult, setBatchResult] = useState<HeteroBatchSummaryDto | null>(null);
  const [batchErr, setBatchErr] = useState<string | null>(null);

  // 只要用户打开过真实照片，Tab 4 系列与批修选择器仅显示真实照片（绝不混入演示样片）
  const selectablePhotos = useMemo(() => {
    const active = photos.filter((p) => !p.trashedAt);
    const real = active.filter((p) => !p.isDemoSample && Boolean(p.filePath));
    return real.length > 0 ? real : active;
  }, [photos]);

  const [seriesSelectedIds, setSeriesSelectedIds] = useState<string[]>(() =>
    selectablePhotos.slice(0, 4).map((p) => p.id),
  );

  useEffect(() => {
    const allowed = new Set(selectablePhotos.map((p) => p.id));
    setSeriesSelectedIds((prev) => {
      const filtered = prev.filter((id) => allowed.has(id));
      return filtered.length === prev.length ? prev : filtered;
    });
  }, [selectablePhotos]);
  const [seriesBusy, setSeriesBusy] = useState(false);
  const [seriesError, setSeriesError] = useState<string | null>(null);
  const [seriesResult, setSeriesResult] = useState<(MasterLabSeriesContinuityDto & { stale?: boolean }) | null>(null);

  const [curateTargetCount, setCurateTargetCount] = useState(3);
  const [curateBusy, setCurateBusy] = useState(false);
  const [curateError, setCurateError] = useState<string | null>(null);
  const [curateResult, setCurateResult] = useState<(MasterLabCurateStoryDto & { stale?: boolean }) | null>(null);

  const [watchInputDir, setWatchInputDir] = useState("");
  const [watchOutputDir, setWatchOutputDir] = useState("");
  const [watchStatus, setWatchStatus] = useState<MasterLabWatchStatusDto>({
    running: false,
    input_dir: null,
    output_dir: null,
    processed_count: 0,
  });
  const [watchBusy, setWatchBusy] = useState(false);
  const [watchError, setWatchError] = useState<string | null>(null);

  // ── Tab 5: 桌面直跑 `.alba-flow.json` ──
  const [flowRunBusy, setFlowRunBusy] = useState(false);
  const [flowRunError, setFlowRunError] = useState<string | null>(null);
  const [flowRunResult, setFlowRunResult] = useState<WorkflowRunOutputDto | null>(null);

  // 打开或运行 WatchFolder 时真实同步后端状态（严禁虚构 processed_count）
  useEffect(() => {
    if (!albaBridge.isDesktop()) return;
    let cancelled = false;
    const poll = async () => {
      const res = await albaBridge.masterlabWatchStatus();
      if (!cancelled && res.ok) {
        setWatchStatus(res.data);
      }
    };
    void poll();
    if (!watchStatus.running) return () => { cancelled = true; };
    const id = window.setInterval(() => {
      void poll();
    }, 3000);
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, [watchStatus.running]);

  // ── 6 维美学 DNA 雷达（同时计算：个人跨图偏好 vs 当前照片特征） ──
  const currentPhotoAxes = useMemo(
    () => recipeToSixAxes(activeRecipe, opticalLab),
    [activeRecipe, opticalLab],
  );

  const radarValues = useMemo(() => {
    const sceneDelta = DNA_SCENE_OFFSETS[dnaScene].delta;
    const explore = explorationRate / 100;
    const hasPersonal = personalTaste.sampleCount > 0;
    return personalTaste.axes.map((pref, i) => {
      // 有个人样本时优先个人跨图偏好，并与所选人格和探索比例融合
      const base = hasPersonal
        ? pref * (1 - explore * 0.45) + persona.radar[i] * (explore * 0.45)
        : persona.radar[i];
      const v = base + sceneDelta[i] * (0.6 + explore * 0.4);
      return Math.max(0.1, Math.min(0.96, v));
    });
  }, [dnaScene, explorationRate, persona.radar, personalTaste.axes, personalTaste.sampleCount]);

  // ── 组装 Tab 3 实验草稿 AiProgram（未改任何字段直接返回原对象深拷贝，100% 保留原有方向/颜色/未展开字段） ──
  const buildDraftAiProgram = (): { program: AiProgramSpec; err: string | null } => {
    const dirty = dirtyAiFieldsRef.current;
    const prog: AiProgramSpec = JSON.parse(JSON.stringify(aiProgram ?? {})) as AiProgramSpec;
    if (dirty.size === 0) {
      return { program: prog, err: null };
    }

    const rigDirty = Array.from(dirty).some((k) => k.startsWith("rig.") || k.startsWith("sun.") || k.startsWith("point.") || k.startsWith("beam.") || k.startsWith("rim."));
    if (rigDirty) {
      const origLights = Array.isArray(prog.rig?.lights) ? [...prog.rig!.lights] : [];
      const lights: VirtualLightSpec[] = origLights.filter((l) => {
        if ("DirectionalSun" in l && (dirty.has("sun.toggle") || dirty.has("sun.azimuth") || dirty.has("sun.intensity"))) return false;
        if ("PointLight" in l && (dirty.has("point.toggle") || dirty.has("point.pos"))) return false;
        if ("VolumetricSunbeam" in l && (dirty.has("beam.toggle") || dirty.has("beam.decay") || dirty.has("beam.steps"))) return false;
        if ("RimLight" in l && dirty.has("rim.toggle")) return false;
        return true;
      });
      if ((dirty.has("sun.toggle") || dirty.has("sun.azimuth") || dirty.has("sun.intensity")) && enableSun) {
        const rad = (sunAzimuth * Math.PI) / 180;
        const baseDir = existingSun?.direction ?? [Number(Math.cos(rad).toFixed(3)), Number(Math.sin(rad).toFixed(3)), 0.55];
        const baseColor = existingSun?.color ?? [sunIntensity * 1.15, sunIntensity * 0.98, sunIntensity * 0.78];
        lights.push({
          DirectionalSun: {
            direction: dirty.has("sun.azimuth")
              ? [Number(Math.cos(rad).toFixed(3)), Number(Math.sin(rad).toFixed(3)), baseDir[2] ?? 0.55]
              : [...baseDir],
            color: dirty.has("sun.intensity")
              ? [sunIntensity * 1.15, sunIntensity * 0.98, sunIntensity * 0.78]
              : [...baseColor],
          },
        });
      }
      if ((dirty.has("point.toggle") || dirty.has("point.pos")) && enablePoint) {
        const basePos = existingPoint?.position ?? [0.62, 0.35, 0.35];
        lights.push({
          PointLight: {
            position: dirty.has("point.pos") ? [pointX, pointY, basePos[2] ?? 0.35] : [...basePos],
            radius: existingPoint?.radius ?? 0.42,
            color: existingPoint?.color ? [...existingPoint.color] : [0.55, 0.44, 0.32],
          },
        });
      }
      if ((dirty.has("beam.toggle") || dirty.has("beam.decay") || dirty.has("beam.steps")) && enableSunbeam) {
        lights.push({
          VolumetricSunbeam: {
            origin: existingSunbeam?.origin ? [...existingSunbeam.origin] : [0.64, 0.22],
            decay: dirty.has("beam.decay") ? beamDecay : (existingSunbeam?.decay ?? beamDecay),
            steps: dirty.has("beam.steps") ? beamSteps : (existingSunbeam?.steps ?? beamSteps),
            color: existingSunbeam?.color ? [...existingSunbeam.color] : [0.42, 0.34, 0.22],
          },
        });
      }
      if (dirty.has("rim.toggle") && enableRim) {
        lights.push({
          RimLight: {
            direction: [-0.6, -0.4, 0.35],
            color: [0.48, 0.58, 0.78],
          },
        });
      }
      if (lights.length > 0) {
        prog.rig = {
          lights,
          relief: dirty.has("rig.relief") ? rigRelief : (prog.rig?.relief ?? rigRelief),
        };
      } else {
        delete prog.rig;
      }
    }

    const opticsDirty = Array.from(dirty).some((k) => k.startsWith("fog.") || k.startsWith("halation.") || k.startsWith("bloom."));
    if (opticsDirty) {
      const optics: NonNullable<AiProgramSpec["optics"]> = { ...(prog.optics ?? {}) };
      if (dirty.has("fog.toggle") || dirty.has("fog.density") || dirty.has("fog.vertical")) {
        if (enableFog) {
          optics.fog = {
            air: prog.optics?.fog?.air ? [...prog.optics.fog.air] : [0.62, 0.68, 0.76],
            density: dirty.has("fog.density") ? fogDensity : (prog.optics?.fog?.density ?? fogDensity),
            vertical: dirty.has("fog.vertical") ? fogVertical : (prog.optics?.fog?.vertical ?? fogVertical),
          };
        } else {
          delete optics.fog;
        }
      }
      if (dirty.has("halation.toggle") || dirty.has("halation.amount") || dirty.has("halation.threshold")) {
        if (enableHalation) {
          optics.halation = {
            threshold: dirty.has("halation.threshold") ? halationThresh : (prog.optics?.halation?.threshold ?? halationThresh),
            radii_px: prog.optics?.halation?.radii_px ? [...prog.optics.halation.radii_px] : [6, 22],
            amount: dirty.has("halation.amount") ? halationAmt : (prog.optics?.halation?.amount ?? halationAmt),
          };
        } else {
          delete optics.halation;
        }
      }
      if (dirty.has("bloom.toggle") || dirty.has("bloom.amount") || dirty.has("bloom.sigma")) {
        if (enableBloom) {
          optics.bloom = {
            threshold: prog.optics?.bloom?.threshold ?? 0.68,
            sigma_px: dirty.has("bloom.sigma") ? bloomSigma : (prog.optics?.bloom?.sigma_px ?? bloomSigma),
            amount: dirty.has("bloom.amount") ? bloomAmt : (prog.optics?.bloom?.amount ?? bloomAmt),
          };
        } else {
          delete optics.bloom;
        }
      }
      if (optics.fog || optics.halation || optics.bloom) {
        prog.optics = optics;
      } else {
        delete prog.optics;
      }
    }

    if (dirty.has("sculpt.toggle") || dirty.has("sculpt.gains") || dirty.has("sculpt.edge")) {
      if (enableSculpt) {
        prog.sculpt = {
          gains: dirty.has("sculpt.gains") ? [...waveletGains] : (prog.sculpt?.gains ?? [...waveletGains]),
          tones: prog.sculpt?.tones ? [...prog.sculpt.tones] : [0.85, 1.0, 0.78],
          edge_sigma: dirty.has("sculpt.edge") ? waveletEdgeSigma : (prog.sculpt?.edge_sigma ?? waveletEdgeSigma),
        };
      } else {
        delete prog.sculpt;
      }
    }

    if (dirty.has("pixels.toggle") || dirty.has("pixels.space") || dirty.has("pixels.opacity") || dirty.has("pixels.delta")) {
      if (enablePixelVm) {
        try {
          const parsed = JSON.parse(vmJsonText);
          if (!Array.isArray(parsed) || parsed.length !== 3) {
            return { program: prog, err: "高级参数代码必须为长度 3 的 JSON 数组（对应 3 个通道）" };
          }
          prog.pixels = {
            delta: dirty.has("pixels.delta") || !prog.pixels?.delta ? [parsed[0], parsed[1], parsed[2]] : prog.pixels.delta,
            space: dirty.has("pixels.space") ? vmSpace : (prog.pixels?.space ?? vmSpace),
            opacity: dirty.has("pixels.opacity") ? vmOpacity : (prog.pixels?.opacity ?? vmOpacity),
          };
        } catch (e) {
          return { program: prog, err: `高级参数代码语法错误：${String(e)}` };
        }
      } else {
        delete prog.pixels;
      }
    }

    return { program: prog, err: null };
  };

  // ── Tab 1: 参考图逆向拆解动作（桌面端零虚构结果！） ──
  const runDesktopReverseGrade = async (refPath: string) => {
    setReverseBusy(true);
    setReverseError(null);
    const fname = refPath.split(/[\\/]/).pop() ?? refPath;
    setRefImageName(fname);
    setLastRefPath(refPath);
    try {
      const res = await albaBridge.masterlabReverseGrade(refPath, activePhoto.filePath ?? null);
      if (res.ok) {
        const mergedPartial: Partial<DevelopRecipe> = {
          ...res.data.recipe,
          ...(res.data.tone_curve ? { toneCurve: { ...cloneDefaultRecipe().toneCurve, ...res.data.tone_curve } } : {}),
          ...(res.data.hsl ? { hsl: { ...cloneDefaultRecipe().hsl, ...res.data.hsl } } : {}),
          ...(res.data.color_grading
            ? { colorGrading: { ...cloneDefaultRecipe().colorGrading, ...res.data.color_grading } }
            : {}),
        };
        const norm = normalizeRecipe(mergedPartial);
        setReverseResult({
          recipe: norm,
          paletteHex: Array.isArray(res.data.palette_hex) ? res.data.palette_hex : [],
          summary: res.data.summary,
          paired: Boolean(res.data.paired),
          deltaEOk: typeof res.data.delta_e_ok === "number" ? res.data.delta_e_ok : null,
          baselineDeltaE: typeof res.data.baseline_delta_e === "number" ? res.data.baseline_delta_e : null,
          hasCurve: Boolean(res.data.tone_curve || res.data.recipe?.toneCurve),
          hasHsl: Boolean(res.data.hsl || res.data.recipe?.hsl),
          stale: false,
        });
        onToast(`参考图吸色完成：${fname}`);
      } else {
        setReverseError(`参考图吸色失败（${fname}）：${res.error}`);
        setReverseResult((prev) => (prev ? { ...prev, stale: true } : null));
      }
    } catch (e) {
      setReverseError(`参考图吸色异常：${String(e)}`);
      setReverseResult((prev) => (prev ? { ...prev, stale: true } : null));
    } finally {
      setReverseBusy(false);
    }
  };

  const handlePickDesktopReference = async () => {
    setReverseError(null);
    try {
      const refPath = await albaBridge.pickReferenceImage();
      if (!refPath) return;
      await runDesktopReverseGrade(refPath);
    } catch (e) {
      setReverseError(`选择参考图失败：${String(e)}`);
    }
  };

  const handleUploadBrowserReference = async (file: File) => {
    setReverseBusy(true);
    setReverseError(null);
    try {
      const url = URL.createObjectURL(file);
      setRefPreviewUrl(url);
      setRefImageName(file.name);
      const loaded = await loadImageUrlAsScene(url);
      const analyzed = reverseGradeFromPixels(loaded.smallPixels, file.name);
      setReverseResult({
        recipe: analyzed.recipe,
        paletteHex: analyzed.paletteHex,
        summary: analyzed.summary,
        paired: false,
        deltaEOk: null,
        baselineDeltaE: null,
        hasCurve: false,
        hasHsl: false,
        stale: false,
      });
      onToast(`已从参考图提取色彩风格：${file.name}`);
    } catch (e) {
      setReverseError(`解析参考图失败：${String(e)}`);
    } finally {
      setReverseBusy(false);
    }
  };

  // ── Tab 2: 光学物理与银盐化学胶片映射与预览（桌面端绝不造假缩略图！） ──
  const opticalToRecipePatch = (cfg: OpticalLabConfig): DevelopRecipe => {
    const preset = FILM_STOCKS.find((s) => s.id === cfg.filmStock);
    const avgContrast = (cfg.hdR.contrast + cfg.hdG.contrast + cfg.hdB.contrast) / 3;
    const avgToe = (cfg.hdR.toe + cfg.hdG.toe + cfg.hdB.toe) / 3;
    const avgShoulder = (cfg.hdR.shoulder + cfg.hdG.shoulder + cfg.hdB.shoulder) / 3;
    const rbWarmth = Math.round((cfg.hdR.contrast - cfg.hdB.contrast) * 65);
    const isMono = cfg.filmStock === "ilford-hp5";
    return normalizeRecipe({
      ...activeRecipe,
      ...(preset?.recipeHint ?? {}),
      contrast: Math.round((avgContrast - 1.0) * 95),
      highlights: Math.round(-avgShoulder * 0.95),
      shadows: Math.round(avgToe * 1.1),
      tempOffset: isMono ? 0 : Math.max(-60, Math.min(60, (preset?.recipeHint.tempOffset ?? 0) + rbWarmth)),
      vibrance: isMono ? 0 : Math.round((cfg.dirInhibition - 25) * 0.65),
      saturation: isMono ? -100 : Math.round((cfg.dirInhibition - 30) * 0.3),
      effects: {
        ...activeRecipe.effects,
        grainAmount: Math.max(activeRecipe.effects.grainAmount, isMono ? 34 : 18),
        vignetteAmount: cfg.bokehEnabled ? Math.min(-18, activeRecipe.effects.vignetteAmount) : activeRecipe.effects.vignetteAmount,
      },
    });
  };

  const handleRunOpticalPreview = async () => {
    setOpticalBusy(true);
    setOpticalError(null);
    // 严格保持用户实际开启的光学层（仅开散景时绝不强制把胶片 enabled 设为 true！）
    const nextCfg: OpticalLabConfig = normalizeOpticalLab(opticalLab);

    if (albaBridge.isDesktop()) {
      if (!activePhoto.filePath) {
        setOpticalError("当前为内置演示图，请先打开本机真实照片再生成高精度胶片与镜头预览。");
        setOpticalPreviewStale(true);
        setOpticalBusy(false);
        return;
      }
      const res = await albaBridge.masterlabOpticalPreview(activePhoto.filePath, nextCfg, {
        recipe: activeRecipe,
        maxEdge: 1600,
        saveSidecar: false,
      });
      if (res.ok) {
        setOpticalPreviewUrl(res.data.preview_data_url);
        setOpticalPreviewStale(false);
        setOpticalNote(`${res.data.summary}（${res.data.elapsed_ms.toFixed(0)} ms）`);
      } else {
        setOpticalError(`效果预览生成失败：${res.error}`);
        setOpticalPreviewStale(true);
      }
      setOpticalBusy(false);
      return;
    }

    if (!scene) {
      setOpticalError("原片底图尚未加载完成，请稍候或点击重试。");
      setOpticalBusy(false);
      return;
    }
    // 非桌面纯浏览器示例模式
    const simulated = opticalToRecipePatch(nextCfg);
    setOpticalPreviewUrl(renderRecipeThumbnailCached(activePhoto.id, scene, simulated));
    setOpticalPreviewStale(false);
    setOpticalNote(
      `网页示例预览：${FILM_STOCKS.find((f) => f.id === nextCfg.filmStock)?.name ?? "自定义胶片"} · 色彩层次 ${nextCfg.dirInhibition}%`,
    );
    setOpticalBusy(false);
  };

  // ── Tab 3: 运行超人类 AiProgram 独立预览（严禁自动写回分支；预览失败绝不污染分支！） ──
  const handleRunAiProgram = async () => {
    setAiProgError(null);
    setVmError(null);
    const { program, err } = buildDraftAiProgram();
    if (err) {
      setVmError(err);
      return;
    }
    setAiProgBusy(true);
    try {
      if (albaBridge.isDesktop()) {
        if (!activePhoto.filePath) {
          setAiProgError("当前为内置演示图，请先打开本机真实照片再生成智能光影预览。");
          setAiProgResult((prev) => (prev ? { ...prev, stale: true } : null));
          return;
        }
        const res = await albaBridge.runAiProgramPreview(
          activePhoto.filePath,
          activeRecipe,
          program,
          1600,
          aiSaveSidecar,
        );
        setAiProgResult({ ...res, stale: false });
        if (aiSaveSidecar && res.sidecar_saved) {
          onUpdateAiProgram(program);
        }
        onToast(res.summary);
      } else {
        if (!scene) {
          setAiProgError("原片底图尚未加载完成，请等待加载后再预览。");
          return;
        }
        // 仅非桌面纯浏览器示例模式模拟
        const simRecipe = normalizeRecipe({
          ...activeRecipe,
          exposureEv: Number((activeRecipe.exposureEv + (enableSun ? sunIntensity * 0.35 : 0)).toFixed(2)),
          highlights: enableHalation ? Math.max(-100, activeRecipe.highlights - 18) : activeRecipe.highlights,
          detail: {
            ...activeRecipe.detail,
            clarity: enableSculpt ? Math.round((waveletGains[2] - 1) * 90) : activeRecipe.detail.clarity,
            texture: enableSculpt ? Math.round((waveletGains[0] - 1) * 90) : activeRecipe.detail.texture,
            dehaze: enableFog ? Math.round(-fogDensity * 55) : activeRecipe.detail.dehaze,
          },
          tempOffset: enableSunbeam ? activeRecipe.tempOffset + 10 : activeRecipe.tempOffset,
        });
        const stageCount =
          (program.rig ? 1 : 0) +
          (program.optics ? 1 : 0) +
          (program.sculpt ? 1 : 0) +
          (program.pixels ? 1 : 0);
        setAiProgResult({
          preview_data_url: renderRecipeThumbnailCached(activePhoto.id, scene, simRecipe),
          width: scene.width,
          height: scene.height,
          elapsed_ms: 14.2,
          sidecar_saved: false,
          summary: `网页示例已预览 ${stageCount} 项光影效果（点击「应用到当前版本」才会生效）`,
          stale: false,
        });
        onToast(`预览完成（含 ${stageCount} 项光影效果，尚未写入当前版本）`);
      }
    } catch (e) {
      setAiProgError(`光影预览失败：${String(e)}`);
      setAiProgResult((prev) => (prev ? { ...prev, stale: true } : null));
    } finally {
      setAiProgBusy(false);
    }
  };

  // ── Tab 4: 批修 / 系列连续性 / 自动策展 / 监控暗房（桌面端零虚构！） ──
  const handleRunHeteroBatch = async () => {
    setBatchErr(null);
    setBatchResult(null);
    if (!albaBridge.isDesktop()) {
      setBatchErr("请在桌面端 Alba 中使用智能批量精修功能。");
      return;
    }
    if (!batchFolder.trim() || !batchOutDir.trim()) {
      setBatchErr("请先选择输入照片文件夹与输出文件夹。");
      return;
    }
    setBatchBusy(true);
    try {
      const res = await albaBridge.runHeteroBatch({
        folder: batchFolder.trim(),
        outputDir: batchOutDir.trim(),
        diversity,
        tasteWarmth: persona.warmth,
        tasteContrast: persona.contrast,
        tasteAtmosphere: persona.atmosphere,
        maxEdge: 2048,
        limit: batchTrialLimit16 ? 16 : null,
      });
      setBatchResult(res);
      const discovered = res.discovered_count ?? res.total;
      onToast(`智能批量精修完成：发现 ${discovered} 张 / 已处理 ${res.total} 张（成功 ${res.succeeded} · ${res.total_ms.toFixed(0)} ms）`);
    } catch (e) {
      setBatchErr(String(e));
    } finally {
      setBatchBusy(false);
    }
  };

  const handleRunSeriesContinuity = async () => {
    setSeriesError(null);
    const selected = selectablePhotos.filter((p) => seriesSelectedIds.includes(p.id));
    if (selected.length < 2) {
      setSeriesError("请至少勾选 2 张照片进行组图色调统一。");
      return;
    }
    setSeriesBusy(true);
    const paths = selected.map((p) => p.filePath).filter((x): x is string => Boolean(x));

    if (albaBridge.isDesktop()) {
      if (paths.length < 2) {
        setSeriesError("所选照片包含内置演示图，请至少勾选 2 张本机照片再运行。");
        setSeriesResult((prev) => (prev ? { ...prev, stale: true } : null));
        setSeriesBusy(false);
        return;
      }
      const res = await albaBridge.masterlabSeriesContinuity(paths);
      if (res.ok) {
        setSeriesResult({ ...res.data, stale: false });
        onToast(res.data.summary);
      } else {
        setSeriesError(`组图色调统一失败：${res.error}`);
        setSeriesResult((prev) => (prev ? { ...prev, stale: true } : null));
      }
      setSeriesBusy(false);
      return;
    }

    // 仅纯浏览器示例模式
    setSeriesResult({
      aligned_count: selected.length,
      delta_ev_rms: 0.14,
      delta_kelvin_rms: 115,
      summary: `网页示例已评估 ${selected.length} 张演示图（桌面端将执行真实组图色调统一）`,
      stale: false,
    });
    setSeriesBusy(false);
  };

  const handleRunCurateStory = async () => {
    setCurateError(null);
    const selected = selectablePhotos.filter((p) => seriesSelectedIds.includes(p.id));
    if (selected.length < 2) {
      setCurateError("请先勾选至少 2 张候选照片再进行自动挑图。");
      return;
    }
    setCurateBusy(true);
    const paths = selected.map((p) => p.filePath).filter((x): x is string => Boolean(x));

    if (albaBridge.isDesktop()) {
      if (paths.length < 2) {
        setCurateError("所选照片包含内置演示图，请至少勾选 2 张本机照片再运行。");
        setCurateResult((prev) => (prev ? { ...prev, stale: true } : null));
        setCurateBusy(false);
        return;
      }
      const res = await albaBridge.masterlabCurateStory(paths, curateTargetCount);
      if (res.ok) {
        setCurateResult({ ...res.data, stale: false });
        onToast(res.data.sequence_summary);
      } else {
        setCurateError(`自动挑图失败：${res.error}`);
        setCurateResult((prev) => (prev ? { ...prev, stale: true } : null));
      }
      setCurateBusy(false);
      return;
    }

    // 仅纯浏览器示例模式
    const sorted = [...selected]
      .sort((a, b) => b.rating - a.rating)
      .slice(0, Math.max(1, Math.min(curateTargetCount, selected.length)));
    setCurateResult({
      selected_paths: sorted.map((p) => p.filename),
      sequence_summary: `浏览器示例态精选 ${sorted.length} 张演示图`,
      narrative_arc: sorted.map((p, i) => `#${i + 1} ${p.filename} (★${p.rating})`),
      stale: false,
    });
    setCurateBusy(false);
  };

  // 仅序列化当前已应用在活动分支上的 aiProgram（为空则保持空，严禁把实验页签草稿偷塞进工作流！）
  const buildFlowPackage = () =>
    buildCanonicalAlbaFlowV2({
      persona: persona.name,
      explorationRate,
      recipe: activeRecipe,
      opticalLab,
      aiProgram: Object.keys(aiProgram).length > 0 ? aiProgram : {},
    });

  const handleToggleWatchFolder = async () => {
    setWatchError(null);
    if (!albaBridge.isDesktop()) {
      setWatchError("自动监控文件夹需要访问本机文件，请在桌面端 Alba 中启动。");
      return;
    }
    setWatchBusy(true);
    if (watchStatus.running) {
      const res = await albaBridge.masterlabWatchStop();
      if (res.ok) {
        setWatchStatus(res.data);
        onToast("已停止自动监控文件夹");
      } else {
        setWatchError(`停止监控失败：${res.error}`);
      }
      setWatchBusy(false);
      return;
    }
    if (!watchInputDir.trim() || !watchOutputDir.trim()) {
      setWatchError("请先选择要监控的输入文件夹与自动输出文件夹。");
      setWatchBusy(false);
      return;
    }
    const flowJson = JSON.stringify(buildFlowPackage());
    const res = await albaBridge.masterlabWatchStart(
      watchInputDir.trim(),
      watchOutputDir.trim(),
      flowJson,
    );
    if (res.ok) {
      setWatchStatus(res.data);
      onToast(`已开启自动监控文件夹：${watchInputDir}`);
    } else {
      setWatchError(`开启监控失败：${res.error}`);
    }
    setWatchBusy(false);
  };

  // ── Tab 5: 规范 `.alba-flow.json` v2 导出 / 导入 / 桌面一键直跑 ──
  const handleExportFlow = () => {
    const flow = buildFlowPackage();
    const blob = new Blob([JSON.stringify(flow, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `alba_workflow_${persona.id}.alba-flow.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    onToast("已导出修图流程方案（包含调色、胶片质感与光影重塑参数）");
  };

  const handleImportFlow = (file: File) => {
    void file.text().then((txt) => {
      try {
        const parsed = parseAlbaFlowPackage(JSON.parse(txt));
        if (parsed) {
          onApplyRecipe(parsed.recipe, `导入流程方案 · ${parsed.persona ?? file.name}`, {
            opticalLab: parsed.opticalLab,
            aiProgram: parsed.aiProgram,
            stepReason: `从修图流程方案 ${file.name} 恢复全部参数`,
          });
          if (parsed.opticalLab) onUpdateOpticalLab(parsed.opticalLab);
          if (parsed.aiProgram) onUpdateAiProgram(parsed.aiProgram);
          if (typeof parsed.explorationRate === "number") setExplorationRate(parsed.explorationRate);
          onToast(`已导入修图流程方案：${file.name}`);
        } else {
          onToast("方案文件中未找到有效的修图参数");
        }
      } catch (e) {
        onToast(`修图流程方案读取失败：${String(e)}`);
      }
    });
  };

  const handleRunWorkflowOnActivePhoto = async () => {
    setFlowRunError(null);
    setFlowRunResult(null);
    if (!albaBridge.isDesktop() || !activePhoto.filePath) {
      setFlowRunError("请先在桌面端打开一张本机照片，再套用修图流程方案。");
      return;
    }
    setFlowRunBusy(true);
    try {
      const flow = buildFlowPackage();
      const baseName = activePhoto.filename.replace(/\.[^.]+$/, "");
      const outDir = activePhoto.filePath.replace(/[\\/][^\\/]+$/, "");
      const sep = outDir.includes("\\") ? "\\" : "/";
      const outputPath = `${outDir}${sep}${baseName}_flow.jpg`;
      const res = await albaBridge.runWorkflowDesktop({
        filePath: activePhoto.filePath,
        outputPath,
        workflow: flow,
        longEdgePx: 2048,
        saveSidecar: true,
      });
      if (res.ok) {
        setFlowRunResult(res.data);
        onToast(`修图流程方案执行完成（${res.data.width}×${res.data.height} · ${res.data.elapsed_ms.toFixed(0)} ms）`);
      } else {
        setFlowRunError(`执行失败：${res.error}`);
      }
    } catch (e) {
      setFlowRunError(`执行异常：${String(e)}`);
    } finally {
      setFlowRunBusy(false);
    }
  };

  // 渲染真实 SVG H-D 胶片特征 S 曲线路径（平滑趾部压缩 + 可调 Gamma 斜率 + 肩部滚降）
  const buildHdPath = (ch: { toe: number; contrast: number; shoulder: number }) => {
    const pts: string[] = [];
    const gamma = Math.max(0.5, Math.min(2.0, ch.contrast));
    const toeStrength = Math.max(0, Math.min(1, ch.toe / 100));
    const shoulderStrength = Math.max(0, Math.min(1, ch.shoulder / 100));
    const slope = 2.6 + gamma * 3.8;
    const mid = 0.5 + (toeStrength - shoulderStrength) * 0.1;
    const rawSig = (u: number) => 1 / (1 + Math.exp(-slope * (u - mid)));
    const s0 = rawSig(0);
    const s1 = rawSig(1);
    const dMin = 0.03 + toeStrength * 0.14;
    const dMax = 0.97 - shoulderStrength * 0.16;

    const steps = 48;
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      // 趾部平滑下压 + 逻辑斯蒂 S 形主段 + 肩部柔和滚降
      const toeWarp = Math.pow(t, 1 + toeStrength * 0.55);
      const shoulderWarp = 1 - Math.pow(1 - toeWarp, 1 + shoulderStrength * 0.45);
      const u = t * 0.55 + shoulderWarp * 0.45;
      const norm = (rawSig(u) - s0) / Math.max(1e-5, s1 - s0);
      const yVal = Math.max(0, Math.min(1, dMin + norm * (dMax - dMin)));
      const sx = 10 + t * 200;
      const sy = 96 - yVal * 84;
      pts.push(`${i === 0 ? "M" : "L"}${sx.toFixed(1)},${sy.toFixed(1)}`);
    }
    return pts.join(" ");
  };

  const renderErrorBanner = (err: string | null, onRetry?: () => void) => {
    if (!err) return null;
    return (
      <div
        data-testid="hyperlab-error-banner"
        className="flex items-center justify-between gap-2 rounded-lg border px-3 py-2 text-[10px]"
        style={{
          borderColor: "var(--alba-danger)",
          background: "rgba(224,90,79,0.14)",
          color: "#ffb4ad",
        }}
      >
        <span className="flex items-center gap-1.5 break-all">
          <AlertTriangle size={12} className="shrink-0" />
          {err}
        </span>
        {onRetry && (
          <button
            type="button"
            onClick={onRetry}
            className="flex shrink-0 items-center gap-1 rounded border px-2 py-0.5 text-[10px] font-medium"
            style={{ borderColor: "var(--alba-danger)", color: "#ffd5d0" }}
          >
            <RotateCcw size={10} />
            重试
          </button>
        )}
      </div>
    );
  };

  return (
    <div
      className="alba-modal-backdrop fixed inset-0 z-50 flex items-center justify-center bg-black/68 p-4 backdrop-blur-md"
      onMouseDown={(e) => {
        backdropMouseDownRef.current = e.target === e.currentTarget;
      }}
      onClick={(e) => {
        if (e.target === e.currentTarget && backdropMouseDownRef.current) {
          onClose();
        }
      }}
      data-testid="hyperlab-modal"
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="hyperlab-modal-title"
        tabIndex={-1}
        onMouseDown={(e) => e.stopPropagation()}
        onClick={(e) => e.stopPropagation()}
        className="alba-modal-surface alba-modal-surface-solid flex max-h-[min(86vh,780px)] w-full max-w-[980px] flex-col overflow-hidden rounded-2xl backdrop-blur-2xl outline-none"
        style={{
          color: "var(--alba-text)",
        }}
      >
        {/* 顶栏 */}
        <div
          className="flex items-center justify-between border-b px-5 py-3"
          style={{ borderColor: "var(--alba-border)" }}
        >
          <div className="flex items-center gap-2.5">
            <FlaskConical size={17} style={{ color: "var(--alba-accent)" }} />
            <div>
              <h2 id="hyperlab-modal-title" className="m-0 text-[13px] font-semibold">
                创意工坊
              </h2>
              <p className="m-0 text-[10px]" style={{ color: "var(--alba-muted)" }}>
                当前照片：{activePhoto.filename} · 风格自由度 {explorationRate}% · 已学习偏好 {personalTaste.sampleCount} 张
              </p>
            </div>
          </div>
          <button
            type="button"
            aria-label="关闭创意工坊"
            onClick={onClose}
            className="rounded-full p-1 hover:opacity-80"
            style={{ color: "var(--alba-muted)" }}
          >
            <X size={16} />
          </button>
        </div>

        {/* 5 页签旗舰液态透镜导航 */}
        <div
          className="flex shrink-0 items-center overflow-x-auto border-b px-4 py-2"
          style={{ background: "var(--alba-surface)", borderColor: "var(--alba-border)" }}
          onMouseDown={(e) => e.stopPropagation()}
          onClick={(e) => e.stopPropagation()}
        >
          <AlbaGlassTabs<LabTabId>
            aria-label="创意工坊页签"
            size="sm"
            value={tab}
            onValueChange={setTab}
            options={[
              {
                value: "looks",
                label: "风格探索与融合",
                icon: <GitMerge />,
                testId: "hyperlab-tab-looks",
              },
              {
                value: "optical",
                label: "胶片与镜头质感",
                icon: <Aperture />,
                testId: "hyperlab-tab-optical",
              },
              {
                value: "aiprogram",
                label: "智能光影重塑",
                icon: <Cpu />,
                testId: "hyperlab-tab-aiprogram",
              },
              {
                value: "batch",
                label: "智能批修与精选",
                icon: <Layers />,
                testId: "hyperlab-tab-batch",
              },
              {
                value: "dna",
                label: "风格偏好与流程",
                icon: <Dna />,
                testId: "hyperlab-tab-dna",
              },
            ]}
          />
        </div>

        {/* 主体滚动区 */}
        <div className="flex-1 overflow-y-auto p-5 text-[11px]">
          {/* ── TAB 1: 6 流派真缩略图光桌 + 3 轴基因杂交 + 参考图深度逆向 ── */}
          {tab === "looks" && (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border px-3 py-1.5 text-[10px]" style={{ background: "var(--alba-surface)", borderColor: "var(--alba-border)" }}>
                <span style={{ color: "var(--alba-muted)" }} data-testid="taste-sample-status">
                  {personalTaste.sampleCount === 0
                    ? "尚未记录个人偏好，给照片打高分或标记留用后会自动学习"
                    : `按个人偏好（${personalTaste.sampleCount} 张）与自由度排序：`}
                </span>
                <div className="flex items-center gap-2">
                  <span>贴近偏好 0%</span>
                  <input
                    type="range"
                    data-testid="looks-exploration-slider"
                    min={0}
                    max={100}
                    step={5}
                    value={explorationRate}
                    onChange={(e) => setExplorationRate(Number(e.target.value))}
                    className="alba-range w-28"
                  />
                  <span>风格自由度 {explorationRate}%</span>
                </div>
              </div>

              {isRealSceneMissing && (
                <div
                  data-testid="hyperlab-real-scene-loading"
                  className="flex items-center justify-between gap-3 rounded-xl border px-3.5 py-2.5 text-[11px]"
                  style={{
                    background: "var(--alba-surface)",
                    borderColor: "var(--alba-accent)",
                    color: "var(--alba-text)",
                  }}
                >
                  <span>
                    正在加载原片底图（{activePhoto.filename}）… 加载完成前不会用演示样片替代。
                  </span>
                  {onRetryLoadScene && (
                    <button
                      type="button"
                      data-testid="hyperlab-retry-base-btn"
                      onClick={onRetryLoadScene}
                      className="flex shrink-0 items-center gap-1 rounded-md border px-2.5 py-1 text-[10px] font-semibold"
                      style={{ borderColor: "var(--alba-accent)", color: "var(--alba-accent)" }}
                    >
                      <RotateCcw size={11} />
                      重试加载底图
                    </button>
                  )}
                </div>
              )}

              <div className="grid grid-cols-3 gap-3">
                {renderedLookThumbs.map((v) => (
                  <div
                    key={v.id}
                    data-testid={`hyperlab-look-card-${v.id}`}
                    className="flex flex-col justify-between overflow-hidden rounded-xl border"
                    style={{ background: "var(--alba-surface)", borderColor: "var(--alba-border)" }}
                  >
                    <div className="relative aspect-[3/2] w-full bg-black/40">
                      {v.thumbUrl ? (
                        <img src={v.thumbUrl} alt={v.name} className="h-full w-full object-cover" />
                      ) : (
                        <div
                          className="flex h-full w-full flex-col items-center justify-center gap-1 text-[10px]"
                          style={{ color: "var(--alba-muted)" }}
                        >
                          <span className="h-3 w-3 animate-pulse rounded-full" style={{ background: "var(--alba-accent-soft)" }} />
                          <span>正在加载原片底图…</span>
                        </div>
                      )}
                      <span
                        className="absolute top-2 left-2 flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-semibold backdrop-blur-md"
                        style={{ background: "rgba(18,18,20,0.78)", color: "#f4f4f6" }}
                      >
                        <span className="h-2 w-2 rounded-full" style={{ background: v.accent }} />
                        {v.name}
                      </span>
                      <span
                        className="absolute right-2 bottom-2 rounded-full px-1.5 py-0.5 font-mono text-[9px]"
                        style={{ background: "rgba(18,18,20,0.78)", color: "#e2b478" }}
                      >
                        {personalTaste.sampleCount === 0
                          ? "默认参考"
                          : `${v.explorationNote} · ${v.matchScore}`}
                      </span>
                    </div>
                    <div className="flex flex-1 flex-col justify-between p-2.5">
                      <p className="m-0 text-[10px] leading-snug" style={{ color: "var(--alba-muted)" }}>
                        {v.tagline}
                      </p>
                      <button
                        type="button"
                        onClick={() => {
                          onAdoptStyle?.(v.id);
                          onApplyRecipe(v.recipe, `精选风格 · ${v.name}`, {
                            stepReason: `应用风格「${v.name}」`,
                          });
                          onClose();
                        }}
                        className="mt-2 w-full rounded-md py-1 text-[10px] font-semibold"
                        style={{ background: "var(--alba-accent-soft)", color: "var(--alba-accent)" }}
                      >
                        应用为新版本
                      </button>
                    </div>
                  </div>
                ))}
              </div>

              {/* 3 轴基因杂交器 */}
              <div
                className="grid grid-cols-[1fr_210px] gap-4 rounded-xl border p-3.5"
                style={{ background: "var(--alba-surface)", borderColor: "var(--alba-border-strong)" }}
              >
                <div className="space-y-2.5">
                  <div className="flex items-center justify-between">
                    <span className="font-semibold">风格混合器（明暗 · 色彩 · 质感 融合比例）</span>
                    <button
                      type="button"
                      onClick={() => {
                        onAdoptStyle?.(varA.id);
                        onApplyRecipe(hybridRecipe, `风格混合 · ${varA.name} × ${varB.name}`, {
                          stepReason: `风格混合（明暗 ${toneMixA}% / 色彩 ${colorMixA}% / 质感 ${detailMixA}%）`,
                        });
                        onClose();
                      }}
                      className="rounded-md px-3 py-1 text-[10px] font-semibold"
                      style={{ background: "var(--alba-accent)", color: "var(--alba-accent-fg)" }}
                    >
                      保存为新版本
                    </button>
                  </div>
                  <div className="grid grid-cols-2 gap-2.5">
                    <label className="flex flex-col gap-1 text-[10px]">
                      <span style={{ color: "var(--alba-muted)" }}>风格 A</span>
                      <select
                        value={parentA}
                        onChange={(e) => setParentA(e.target.value)}
                        className="rounded border px-2 py-1"
                        style={{ background: "var(--alba-panel)", borderColor: "var(--alba-border)" }}
                      >
                        {baseVariants.map((v) => (
                          <option key={v.id} value={v.id}>{v.name}</option>
                        ))}
                      </select>
                    </label>
                    <label className="flex flex-col gap-1 text-[10px]">
                      <span style={{ color: "var(--alba-muted)" }}>风格 B</span>
                      <select
                        value={parentB}
                        onChange={(e) => setParentB(e.target.value)}
                        className="rounded border px-2 py-1"
                        style={{ background: "var(--alba-panel)", borderColor: "var(--alba-border)" }}
                      >
                        {baseVariants.map((v) => (
                          <option key={v.id} value={v.id}>{v.name}</option>
                        ))}
                      </select>
                    </label>
                  </div>
                  <div className="grid grid-cols-3 gap-2.5">
                    <label className="flex flex-col gap-1 text-[10px]">
                      <span>明暗：A {toneMixA}% / B {100 - toneMixA}%</span>
                      <input type="range" min={0} max={100} value={toneMixA} onChange={(e) => setToneMixA(Number(e.target.value))} className="alba-range w-full" />
                    </label>
                    <label className="flex flex-col gap-1 text-[10px]">
                      <span>色彩：A {colorMixA}% / B {100 - colorMixA}%</span>
                      <input type="range" min={0} max={100} value={colorMixA} onChange={(e) => setColorMixA(Number(e.target.value))} className="alba-range w-full" />
                    </label>
                    <label className="flex flex-col gap-1 text-[10px]">
                      <span>质感：A {detailMixA}% / B {100 - detailMixA}%</span>
                      <input type="range" min={0} max={100} value={detailMixA} onChange={(e) => setDetailMixA(Number(e.target.value))} className="alba-range w-full" />
                    </label>
                  </div>
                  <div className="flex flex-wrap gap-2 font-mono text-[9px]" style={{ color: "var(--alba-muted)" }}>
                    <span>曝光 {hybridRecipe.exposureEv >= 0 ? "+" : ""}{hybridRecipe.exposureEv} EV</span>
                    <span>对比度 {hybridRecipe.contrast}</span>
                    <span>色温 {hybridRecipe.tempOffset}</span>
                    <span>清晰度 {hybridRecipe.detail.clarity}</span>
                    <span>颗粒 {hybridRecipe.effects.grainAmount}</span>
                    <span>滤镜强度 {hybridRecipe.lutStrength}%</span>
                  </div>
                </div>
                <div className="flex flex-col justify-between overflow-hidden rounded-lg border" style={{ borderColor: "var(--alba-border)", background: "var(--alba-panel)" }}>
                  {hybridThumb ? (
                    <img src={hybridThumb} alt="融合实时预览" className="aspect-[3/2] w-full object-cover" />
                  ) : (
                    <div
                      className="flex aspect-[3/2] w-full items-center justify-center text-[10px]"
                      style={{ color: "var(--alba-muted)" }}
                    >
                      等待原片底图加载…
                    </div>
                  )}
                  <div className="px-2 py-1 text-center text-[9px]" style={{ color: "var(--alba-accent)" }}>
                    实时融合预览
                  </div>
                </div>
              </div>

              {/* 参考图深度逆向拆解 */}
              <div
                className="space-y-2.5 rounded-xl border p-3.5"
                style={{ background: "var(--alba-surface)", borderColor: "var(--alba-border)" }}
              >
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="font-semibold">参考图吸色</div>
                    <div className="text-[10px]" style={{ color: "var(--alba-muted)" }}>
                      选择一张喜欢的参考图，自动提取它的明暗、色调与色彩风格（包含曲线与分色调整）。
                    </div>
                  </div>
                  <div className="flex shrink-0 items-center gap-1.5">
                    {albaBridge.isDesktop() ? (
                      <button
                        type="button"
                        disabled={reverseBusy}
                        onClick={handlePickDesktopReference}
                        className="flex items-center gap-1 rounded-md px-2.5 py-1.5 text-[10px] font-semibold"
                        style={{ background: "var(--alba-accent)", color: "var(--alba-accent-fg)" }}
                      >
                        <ImagePlus size={11} />
                        {reverseBusy ? "吸色分析中…" : "选择参考图"}
                      </button>
                    ) : (
                      <label
                        className="flex cursor-pointer items-center gap-1 rounded-md border px-2.5 py-1.5 text-[10px] font-medium"
                        style={{ borderColor: "var(--alba-border-strong)", color: "var(--alba-text)" }}
                      >
                        <Upload size={11} />
                        上传参考图吸色
                        <input
                          type="file"
                          accept="image/*"
                          className="hidden"
                          onChange={(e) => {
                            const f = e.target.files?.[0];
                            if (f) void handleUploadBrowserReference(f);
                            e.currentTarget.value = "";
                          }}
                        />
                      </label>
                    )}
                  </div>
                </div>

                {renderErrorBanner(reverseError, lastRefPath ? () => void runDesktopReverseGrade(lastRefPath) : undefined)}

                {reverseResult && (
                  <div
                    className="flex items-center gap-3 rounded-lg border p-2.5"
                    style={{
                      background: "var(--alba-panel)",
                      borderColor: reverseResult.stale ? "var(--alba-border-strong)" : "var(--alba-accent)",
                      opacity: reverseResult.stale ? 0.72 : 1,
                    }}
                  >
                    {refPreviewUrl && (
                      <img src={refPreviewUrl} alt={refImageName ?? "ref"} className="h-16 w-24 shrink-0 rounded object-cover" />
                    )}
                    <div className="min-w-0 flex-1 space-y-1">
                      <div className="flex flex-wrap items-center gap-1.5 text-[11px] font-medium">
                        {reverseResult.stale && (
                          <span className="rounded px-1.5 py-0.5 text-[9px]" style={{ background: "rgba(224,90,79,0.2)", color: "#ffb4ad" }}>
                            旧结果
                          </span>
                        )}
                        <span>{reverseResult.summary}</span>
                      </div>
                      <div className="flex flex-wrap items-center gap-2 font-mono text-[9px]" style={{ color: "var(--alba-muted)" }}>
                        {reverseResult.paired && reverseResult.deltaEOk !== null ? (
                          <span style={{ color: "var(--alba-ok)" }}>
                            色彩还原度（偏差 {reverseResult.deltaEOk.toFixed(2)}）
                            {reverseResult.baselineDeltaE !== null ? `（原始偏差 ${reverseResult.baselineDeltaE.toFixed(2)}）` : ""}
                          </span>
                        ) : (
                          <span>单参考图分析（未对比原片差异）</span>
                        )}
                        <span>曲线：{reverseResult.hasCurve ? "已提取" : "默认"}</span>
                        <span>分色：{reverseResult.hasHsl ? "已提取" : "默认"}</span>
                      </div>
                      {reverseResult.paletteHex.length > 0 && (
                        <div className="flex flex-wrap items-center gap-1">
                          {reverseResult.paletteHex.map((hex, i) => (
                            <span
                              key={`${hex}-${i}`}
                              className="inline-flex items-center gap-1 rounded border px-1.5 py-0.5 font-mono text-[9px]"
                              style={{ borderColor: "var(--alba-border)" }}
                            >
                              <span className="h-2.5 w-2.5 rounded-sm" style={{ background: hex }} />
                              {hex}
                            </span>
                          ))}
                        </div>
                      )}
                    </div>
                    <button
                      type="button"
                      onClick={() => {
                        onApplyRecipe(reverseResult.recipe, `参考图吸色 · ${refImageName ?? "参考图"}`, {
                          stepReason: reverseResult.summary,
                        });
                        onClose();
                      }}
                      className="shrink-0 rounded-md px-3 py-1.5 text-[10px] font-semibold"
                      style={{ background: "var(--alba-accent)", color: "var(--alba-accent-fg)" }}
                    >
                      应用为新版本
                    </button>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* ── TAB 2: 光学物理与 3 层银盐化学胶片实验室 ── */}
          {tab === "optical" && (
            <div className="space-y-4">
              <div>
                <div className="mb-1.5 flex items-center justify-between">
                  <span className="font-semibold">胶片反差曲线与色彩层次</span>
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      data-testid="optical-preview-btn"
                      disabled={opticalBusy}
                      onClick={handleRunOpticalPreview}
                      className="flex items-center gap-1 rounded-md border px-2.5 py-1 text-[10px] font-medium"
                      style={{ borderColor: "var(--alba-accent)", color: "var(--alba-accent)" }}
                    >
                      <Eye size={11} />
                      {opticalBusy ? "预览生成中…" : "生成预览"}
                    </button>
                    <button
                      type="button"
                      data-testid="optical-apply-btn"
                      onClick={() => {
                        const nextOpt = hasActiveOpticalLab(opticalLab)
                          ? opticalLab
                          : { ...opticalLab, enabled: true };
                        const mapped = nextOpt.enabled ? opticalToRecipePatch(nextOpt) : activeRecipe;
                        onUpdateOpticalLab(nextOpt);
                        onApplyRecipe(
                          mapped,
                          nextOpt.enabled
                            ? `胶片质感 · ${FILM_STOCKS.find((s) => s.id === nextOpt.filmStock)?.name ?? "自定义胶片"}`
                            : `镜头质感 · ${nextOpt.bokehEnabled ? "虚化光斑" : ""}${nextOpt.bokehEnabled && nextOpt.anamorphicEnabled ? "+" : ""}${nextOpt.anamorphicEnabled ? "拉丝光效" : ""}`,
                          {
                            opticalLab: nextOpt,
                            stepReason: `应用胶片与镜头质感参数到当前版本`,
                          },
                        );
                        onClose();
                      }}
                      className="rounded-md px-3 py-1 text-[10px] font-semibold"
                      style={{ background: "var(--alba-accent)", color: "var(--alba-accent-fg)" }}
                    >
                      应用到当前版本
                    </button>
                  </div>
                </div>
                <div className="grid grid-cols-5 gap-2">
                  {FILM_STOCKS.map((stock) => {
                    const active = opticalLab.filmStock === stock.id;
                    return (
                      <button
                        key={stock.id}
                        type="button"
                        onClick={() =>
                          onUpdateOpticalLab({
                            ...opticalLab,
                            enabled: true,
                            filmStock: stock.id,
                            ...stock.config,
                          })
                        }
                        className="rounded-xl border p-2.5 text-left transition-colors"
                        style={{
                          background: active ? "var(--alba-accent-soft)" : "var(--alba-surface)",
                          borderColor: active ? "var(--alba-accent)" : "var(--alba-border)",
                        }}
                      >
                        <div className="flex items-center gap-1 font-semibold">
                          <Film size={11} style={{ color: active ? "var(--alba-accent)" : "var(--alba-muted)" }} />
                          <span>{stock.name}</span>
                        </div>
                        <div className="mt-0.5 font-mono text-[9px]" style={{ color: "var(--alba-accent)" }}>
                          {stock.iso}
                        </div>
                        <p className="mt-1 mb-0 text-[9px] leading-snug" style={{ color: "var(--alba-muted)" }}>
                          {stock.desc}
                        </p>
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* H-D 三层独立滑块 + SVG H-D 特性曲线图 */}
              <div className="grid grid-cols-[1fr_240px] gap-3">
                <div
                  className="space-y-2.5 rounded-xl border p-3"
                  style={{ background: "var(--alba-surface)", borderColor: "var(--alba-border)" }}
                >
                  <div className="grid grid-cols-3 gap-3">
                    {(
                      [
                        { key: "hdR", label: "红色通道", color: "#e86a60" },
                        { key: "hdG", label: "绿色通道", color: "#68c78a" },
                        { key: "hdB", label: "蓝色通道", color: "#5fa8d3" },
                      ] as const
                    ).map((ch) => {
                      const val = opticalLab[ch.key];
                      return (
                        <div key={ch.key} className="space-y-1.5 rounded-lg border p-2" style={{ background: "var(--alba-panel)", borderColor: "var(--alba-border)" }}>
                          <div className="font-semibold" style={{ color: ch.color }}>{ch.label}</div>
                          <label className="flex flex-col text-[9px]">
                            <span>暗部过渡 ({val.toe})</span>
                            <input
                              type="range"
                              min={0}
                              max={100}
                              value={val.toe}
                              onChange={(e) =>
                                onUpdateOpticalLab({
                                  ...opticalLab,
                                  enabled: true,
                                  filmStock: "custom",
                                  [ch.key]: { ...val, toe: Number(e.target.value) },
                                })
                              }
                              className="alba-range w-full"
                            />
                          </label>
                          <label className="flex flex-col text-[9px]">
                            <span>反差强度 ({val.contrast.toFixed(2)})</span>
                            <input
                              type="range"
                              min={0.5}
                              max={2.0}
                              step={0.02}
                              value={val.contrast}
                              onChange={(e) =>
                                onUpdateOpticalLab({
                                  ...opticalLab,
                                  enabled: true,
                                  filmStock: "custom",
                                  [ch.key]: { ...val, contrast: Number(e.target.value) },
                                })
                              }
                              className="alba-range w-full"
                            />
                          </label>
                          <label className="flex flex-col text-[9px]">
                            <span>高光过渡 ({val.shoulder})</span>
                            <input
                              type="range"
                              min={0}
                              max={100}
                              value={val.shoulder}
                              onChange={(e) =>
                                onUpdateOpticalLab({
                                  ...opticalLab,
                                  enabled: true,
                                  filmStock: "custom",
                                  [ch.key]: { ...val, shoulder: Number(e.target.value) },
                                })
                              }
                              className="alba-range w-full"
                            />
                          </label>
                        </div>
                      );
                    })}
                  </div>
                  <label className="flex items-center justify-between gap-3 pt-1 text-[10px]">
                    <span>色彩联动层次（色彩纯净度）: {opticalLab.dirInhibition}%</span>
                    <input
                      type="range"
                      min={0}
                      max={100}
                      value={opticalLab.dirInhibition}
                      onChange={(e) => onUpdateOpticalLab({ ...opticalLab, enabled: true, dirInhibition: Number(e.target.value) })}
                      className="alba-range w-48"
                    />
                  </label>
                </div>

                {/* SVG H-D 特性曲线可视化 */}
                <div
                  className="flex flex-col justify-between rounded-xl border p-3"
                  style={{ background: "var(--alba-surface)", borderColor: "var(--alba-border)" }}
                >
                  <div className="text-[10px] font-semibold">胶片反差曲线</div>
                  <svg viewBox="0 0 220 110" data-testid="hd-curve-svg" className="my-1 w-full rounded" style={{ background: "var(--alba-panel)" }}>
                    <line x1="10" y1="96" x2="210" y2="12" stroke="rgba(255,255,255,0.12)" strokeDasharray="3 3" />
                    <path d={buildHdPath(opticalLab.hdR)} fill="none" stroke="#e86a60" strokeWidth={1.6} />
                    <path d={buildHdPath(opticalLab.hdG)} fill="none" stroke="#68c78a" strokeWidth={1.6} />
                    <path d={buildHdPath(opticalLab.hdB)} fill="none" stroke="#5fa8d3" strokeWidth={1.6} />
                  </svg>
                  <div className="flex justify-between font-mono text-[9px]" style={{ color: "var(--alba-subtle)" }}>
                    <span>暗部</span>
                    <span>中间调</span>
                    <span>高光</span>
                  </div>
                </div>
              </div>

              {/* 物理线性光圈散景（独立焦点 X/Y + 焦平面深度）+ 2× 变形镜头拉丝炫光 */}
              <div className="grid grid-cols-2 gap-3">
                <div
                  className="space-y-2 rounded-xl border p-3"
                  style={{ background: "var(--alba-surface)", borderColor: "var(--alba-border)" }}
                >
                  <label className="flex items-center justify-between font-semibold">
                    <span>虚化与焦外光斑</span>
                    <input
                      type="checkbox"
                      data-testid="optical-bokeh-checkbox"
                      checked={opticalLab.bokehEnabled}
                      onChange={(e) => onUpdateOpticalLab({ ...opticalLab, bokehEnabled: e.target.checked })}
                    />
                  </label>
                  <div className="grid grid-cols-4 gap-1">
                    {(
                      [
                        { id: "circle", label: "圆形" },
                        { id: "polygon", label: "多边形" },
                        { id: "swirl", label: "旋焦" },
                        { id: "bubble", label: "泡泡焦" },
                      ] as Array<{ id: BokehApertureShape; label: string }>
                    ).map((b) => (
                      <button
                        key={b.id}
                        type="button"
                        onClick={() => onUpdateOpticalLab({ ...opticalLab, bokehEnabled: true, bokehShape: b.id })}
                        className="rounded border py-1 text-[10px]"
                        style={{
                          background: opticalLab.bokehShape === b.id ? "var(--alba-accent-soft)" : "var(--alba-panel)",
                          borderColor: opticalLab.bokehShape === b.id ? "var(--alba-accent)" : "var(--alba-border)",
                          color: opticalLab.bokehShape === b.id ? "var(--alba-accent)" : "var(--alba-muted)",
                        }}
                      >
                        {b.label}
                      </button>
                    ))}
                  </div>
                  <div className="grid grid-cols-2 gap-2 text-[10px]">
                    <label className="flex flex-col gap-0.5">
                      <span>光圈值 f/{opticalLab.bokehFStop.toFixed(1)}</span>
                      <input
                        type="range"
                        min={1.2}
                        max={8.0}
                        step={0.1}
                        value={opticalLab.bokehFStop}
                        onChange={(e) => onUpdateOpticalLab({ ...opticalLab, bokehEnabled: true, bokehFStop: Number(e.target.value) })}
                        className="alba-range w-full"
                      />
                    </label>
                    <label className="flex flex-col gap-0.5">
                      <span>焦平面深度 {Math.round(opticalLab.bokehFocusDepth * 100)}%</span>
                      <input
                        type="range"
                        min={0}
                        max={1}
                        step={0.02}
                        value={opticalLab.bokehFocusDepth}
                        onChange={(e) => onUpdateOpticalLab({ ...opticalLab, bokehEnabled: true, bokehFocusDepth: Number(e.target.value) })}
                        className="alba-range w-full"
                      />
                    </label>
                    <label className="flex flex-col gap-0.5">
                      <span>焦点位置 X ({Math.round(opticalLab.bokehFocusX * 100)}%)</span>
                      <input
                        type="range"
                        min={0}
                        max={1}
                        step={0.02}
                        value={opticalLab.bokehFocusX}
                        onChange={(e) => onUpdateOpticalLab({ ...opticalLab, bokehEnabled: true, bokehFocusX: Number(e.target.value) })}
                        className="alba-range w-full"
                      />
                    </label>
                    <label className="flex flex-col gap-0.5">
                      <span>焦点位置 Y ({Math.round(opticalLab.bokehFocusY * 100)}%)</span>
                      <input
                        type="range"
                        min={0}
                        max={1}
                        step={0.02}
                        value={opticalLab.bokehFocusY}
                        onChange={(e) => onUpdateOpticalLab({ ...opticalLab, bokehEnabled: true, bokehFocusY: Number(e.target.value) })}
                        className="alba-range w-full"
                      />
                    </label>
                    <label className="col-span-2 flex flex-col gap-0.5">
                      <span>清晰范围 ({Math.round((opticalLab.bokehFocusBand ?? 0.18) * 100)}%)</span>
                      <input
                        type="range"
                        min={0.04}
                        max={0.6}
                        step={0.02}
                        value={opticalLab.bokehFocusBand ?? 0.18}
                        onChange={(e) => onUpdateOpticalLab({ ...opticalLab, bokehEnabled: true, bokehFocusBand: Number(e.target.value) })}
                        className="alba-range w-full"
                      />
                    </label>
                  </div>
                </div>

                <div
                  className="space-y-2 rounded-xl border p-3"
                  style={{ background: "var(--alba-surface)", borderColor: "var(--alba-border)" }}
                >
                  <label className="flex items-center justify-between font-semibold">
                    <span>电影镜头拉丝光效</span>
                    <input
                      type="checkbox"
                      data-testid="optical-flare-checkbox"
                      checked={opticalLab.anamorphicEnabled}
                      onChange={(e) => onUpdateOpticalLab({ ...opticalLab, anamorphicEnabled: e.target.checked })}
                    />
                  </label>
                  <div className="grid grid-cols-2 gap-1.5">
                    {(
                      [
                        { id: "blue", label: "科幻冷蓝拉丝", color: "#5fa8d3" },
                        { id: "amber", label: "经典暖琥珀拉丝", color: "#e2b478" },
                      ] as const
                    ).map((t) => (
                      <button
                        key={t.id}
                        type="button"
                        onClick={() => onUpdateOpticalLab({ ...opticalLab, anamorphicEnabled: true, anamorphicTint: t.id })}
                        className="flex items-center justify-center gap-1.5 rounded border py-1 text-[10px]"
                        style={{
                          background: opticalLab.anamorphicTint === t.id ? "var(--alba-accent-soft)" : "var(--alba-panel)",
                          borderColor: opticalLab.anamorphicTint === t.id ? "var(--alba-accent)" : "var(--alba-border)",
                        }}
                      >
                        <span className="h-2 w-2 rounded-full" style={{ background: t.color }} />
                        {t.label}
                      </button>
                    ))}
                  </div>
                  <div className="grid grid-cols-2 gap-2">
                    <label className="flex flex-col text-[10px]">
                      <span>炫光强度 {opticalLab.anamorphicStrength}%</span>
                      <input
                        type="range"
                        min={0}
                        max={100}
                        value={opticalLab.anamorphicStrength}
                        onChange={(e) => onUpdateOpticalLab({ ...opticalLab, anamorphicEnabled: true, anamorphicStrength: Number(e.target.value) })}
                        className="alba-range w-full"
                      />
                    </label>
                    <label className="flex flex-col text-[10px]">
                      <span>触发阈值 {opticalLab.anamorphicThreshold.toFixed(2)}</span>
                      <input
                        type="range"
                        min={0.3}
                        max={0.98}
                        step={0.02}
                        value={opticalLab.anamorphicThreshold}
                        onChange={(e) => onUpdateOpticalLab({ ...opticalLab, anamorphicEnabled: true, anamorphicThreshold: Number(e.target.value) })}
                        className="alba-range w-full"
                      />
                    </label>
                  </div>
                </div>
              </div>

              {renderErrorBanner(opticalError, () => void handleRunOpticalPreview())}

              {opticalPreviewUrl && (
                <div
                  className="flex items-center justify-between gap-3 rounded-xl border p-3"
                  style={{
                    background: "var(--alba-surface)",
                    borderColor: opticalPreviewStale ? "var(--alba-border-strong)" : "var(--alba-ok)",
                    opacity: opticalPreviewStale ? 0.72 : 1,
                  }}
                >
                  <div className="flex items-center gap-3">
                    <img src={opticalPreviewUrl} alt="光学预览" className="h-24 w-36 rounded-lg object-cover" />
                    <div className="space-y-1">
                      <div className="flex items-center gap-1.5 font-semibold" style={{ color: opticalPreviewStale ? "var(--alba-muted)" : "var(--alba-ok)" }}>
                        {opticalPreviewStale && (
                          <span className="rounded px-1.5 py-0.5 text-[9px]" style={{ background: "rgba(224,90,79,0.2)", color: "#ffb4ad" }}>
                            旧结果
                          </span>
                        )}
                        效果预览已生成
                      </div>
                      <div className="text-[10px]" style={{ color: "var(--alba-muted)" }}>{opticalNote}</div>
                    </div>
                  </div>
                  {onShowBakedPreview && (
                    <button
                      type="button"
                      onClick={() => {
                        onShowBakedPreview(opticalPreviewUrl, opticalNote ?? "胶片与镜头质感预览");
                        onClose();
                      }}
                      className="shrink-0 rounded-md border px-2.5 py-1 text-[10px] font-medium"
                      style={{ borderColor: "var(--alba-accent)", color: "var(--alba-accent)" }}
                    >
                      在主画布查看
                    </button>
                  )}
                </div>
              )}
            </div>
          )}

          {/* ── TAB 3: 超人类 AiProgram 可视化编排工作室 ── */}
          {tab === "aiprogram" && (
            <div className="space-y-3">
              <div className="grid grid-cols-2 gap-3">
                {/* 2.5D 虚拟重打光 */}
                <div className="space-y-2 rounded-xl border p-3" style={{ background: "var(--alba-surface)", borderColor: "var(--alba-border)" }}>
                  <div className="font-semibold">定向阳光与补光</div>
                  <div className="grid grid-cols-2 gap-1.5 text-[10px]">
                    <label className="flex items-center gap-1.5">
                      <input type="checkbox" className="accent-[var(--alba-accent)]" checked={enableSun} onChange={(e) => { markAiDirty("sun.toggle"); setEnableSun(e.target.checked); }} />
                      定向阳光
                    </label>
                    <label className="flex items-center gap-1.5">
                      <input type="checkbox" className="accent-[var(--alba-accent)]" checked={enablePoint} onChange={(e) => { markAiDirty("point.toggle"); setEnablePoint(e.target.checked); }} />
                      局部补光
                    </label>
                    <label className="flex items-center gap-1.5">
                      <input type="checkbox" className="accent-[var(--alba-accent)]" checked={enableSunbeam} onChange={(e) => { markAiDirty("beam.toggle"); setEnableSunbeam(e.target.checked); }} />
                      丁达尔光束
                    </label>
                    <label className="flex items-center gap-1.5">
                      <input type="checkbox" className="accent-[var(--alba-accent)]" checked={enableRim} onChange={(e) => { markAiDirty("rim.toggle"); setEnableRim(e.target.checked); }} />
                      主体轮廓光
                    </label>
                  </div>
                  <div className="grid grid-cols-2 gap-2 text-[10px]">
                    <label className="flex flex-col">
                      <span>阳光方向 {sunAzimuth}°</span>
                      <input type="range" className="alba-range" min={-180} max={180} value={sunAzimuth} onChange={(e) => { markAiDirty("sun.azimuth"); setSunAzimuth(Number(e.target.value)); }} />
                    </label>
                    <label className="flex flex-col">
                      <span>光照强度 {sunIntensity.toFixed(2)}</span>
                      <input type="range" className="alba-range" min={0.05} max={1.5} step={0.05} value={sunIntensity} onChange={(e) => { markAiDirty("sun.intensity"); setSunIntensity(Number(e.target.value)); }} />
                    </label>
                    <label className="flex flex-col">
                      <span>光束精细度 {beamSteps}</span>
                      <input type="range" className="alba-range" min={8} max={32} step={4} value={beamSteps} onChange={(e) => { markAiDirty("beam.steps"); setBeamSteps(Number(e.target.value)); }} />
                    </label>
                    <label className="flex flex-col">
                      <span>光束柔和度 {beamDecay.toFixed(2)}</span>
                      <input type="range" className="alba-range" min={0.4} max={3.0} step={0.1} value={beamDecay} onChange={(e) => { markAiDirty("beam.decay"); setBeamDecay(Number(e.target.value)); }} />
                    </label>
                    <label className="col-span-2 flex flex-col">
                      <span>立体起伏度 {rigRelief.toFixed(1)}</span>
                      <input type="range" className="alba-range" min={0.5} max={8.0} step={0.1} value={rigRelief} onChange={(e) => { markAiDirty("rig.relief"); setRigRelief(Number(e.target.value)); }} />
                    </label>
                  </div>
                  {enablePoint && (
                    <div className="grid grid-cols-2 gap-2 text-[9px]" style={{ color: "var(--alba-muted)" }}>
                      <label className="flex flex-col">
                        <span>点光 X ({pointX.toFixed(2)})</span>
                        <input type="range" className="alba-range" min={0} max={1} step={0.02} value={pointX} onChange={(e) => { markAiDirty("point.pos"); setPointX(Number(e.target.value)); }} />
                      </label>
                      <label className="flex flex-col">
                        <span>点光 Y ({pointY.toFixed(2)})</span>
                        <input type="range" className="alba-range" min={0} max={1} step={0.02} value={pointY} onChange={(e) => { markAiDirty("point.pos"); setPointY(Number(e.target.value)); }} />
                      </label>
                    </div>
                  )}
                </div>

                {/* 光学大气 */}
                <div className="space-y-2 rounded-xl border p-3" style={{ background: "var(--alba-surface)", borderColor: "var(--alba-border)" }}>
                  <div className="font-semibold">氛围与柔焦光晕</div>
                  <div className="space-y-1.5 text-[10px]">
                    <div className="flex items-center justify-between">
                      <label className="flex items-center gap-1.5">
                        <input type="checkbox" className="accent-[var(--alba-accent)]" checked={enableFog} onChange={(e) => { markAiDirty("fog.toggle"); setEnableFog(e.target.checked); }} />
                        氛围薄雾（浓度 {fogDensity.toFixed(2)}）
                      </label>
                      <input type="range" min={0.05} max={0.9} step={0.03} value={fogDensity} onChange={(e) => { markAiDirty("fog.density"); setFogDensity(Number(e.target.value)); }} className="alba-range w-28" />
                    </div>
                    {enableFog && (
                      <div className="flex items-center justify-between pl-4 text-[9px]" style={{ color: "var(--alba-muted)" }}>
                        <span>纵深渐变 ({fogVertical.toFixed(2)})</span>
                        <input type="range" min={0} max={1} step={0.05} value={fogVertical} onChange={(e) => { markAiDirty("fog.vertical"); setFogVertical(Number(e.target.value)); }} className="alba-range w-28" />
                      </div>
                    )}
                    <div className="flex items-center justify-between">
                      <label className="flex items-center gap-1.5">
                        <input type="checkbox" className="accent-[var(--alba-accent)]" checked={enableHalation} onChange={(e) => { markAiDirty("halation.toggle"); setEnableHalation(e.target.checked); }} />
                        高光红橙光晕 ({halationAmt.toFixed(2)})
                      </label>
                      <input type="range" min={0.05} max={1.0} step={0.03} value={halationAmt} onChange={(e) => { markAiDirty("halation.amount"); setHalationAmt(Number(e.target.value)); }} className="alba-range w-28" />
                    </div>
                    {enableHalation && (
                      <div className="flex items-center justify-between pl-4 text-[9px]" style={{ color: "var(--alba-muted)" }}>
                        <span>触发亮度 ({halationThresh.toFixed(2)})</span>
                        <input type="range" min={0.35} max={0.98} step={0.02} value={halationThresh} onChange={(e) => { markAiDirty("halation.threshold"); setHalationThresh(Number(e.target.value)); }} className="alba-range w-28" />
                      </div>
                    )}
                    <div className="flex items-center justify-between">
                      <label className="flex items-center gap-1.5">
                        <input type="checkbox" className="accent-[var(--alba-accent)]" checked={enableBloom} onChange={(e) => { markAiDirty("bloom.toggle"); setEnableBloom(e.target.checked); }} />
                        柔焦光晕 ({bloomAmt.toFixed(2)})
                      </label>
                      <input type="range" min={0.05} max={0.9} step={0.03} value={bloomAmt} onChange={(e) => { markAiDirty("bloom.amount"); setBloomAmt(Number(e.target.value)); }} className="alba-range w-28" />
                    </div>
                    {enableBloom && (
                      <div className="flex items-center justify-between pl-4 text-[9px]" style={{ color: "var(--alba-muted)" }}>
                        <span>光晕范围 ({bloomSigma}px)</span>
                        <input type="range" min={4} max={36} step={2} value={bloomSigma} onChange={(e) => { markAiDirty("bloom.sigma"); setBloomSigma(Number(e.target.value)); }} className="alba-range w-28" />
                      </div>
                    )}
                  </div>
                </div>
              </div>

              {/* 5 频段小波雕塑 */}
              <div className="space-y-2 rounded-xl border p-3" style={{ background: "var(--alba-surface)", borderColor: "var(--alba-border)" }}>
                <div className="flex items-center justify-between">
                  <label className="flex items-center gap-1.5 font-semibold">
                    <input type="checkbox" className="accent-[var(--alba-accent)]" checked={enableSculpt} onChange={(e) => { markAiDirty("sculpt.toggle"); setEnableSculpt(e.target.checked); }} />
                    多层次细节增强
                  </label>
                  <label className="flex items-center gap-2 text-[10px]" style={{ color: "var(--alba-muted)" }}>
                    <span>边缘保护 {waveletEdgeSigma.toFixed(2)}</span>
                    <input type="range" min={0.04} max={0.4} step={0.01} value={waveletEdgeSigma} onChange={(e) => { markAiDirty("sculpt.edge"); setWaveletEdgeSigma(Number(e.target.value)); }} className="alba-range w-24" />
                  </label>
                </div>
                <div className="grid grid-cols-5 gap-2 text-[10px]">
                  {(["极细", "纹理", "局部", "立体", "大光影"] as const).map((lbl, idx) => (
                    <label key={lbl} className="flex flex-col gap-1">
                      <span className="flex justify-between">
                        <span>{lbl}</span>
                        <span className="font-mono" style={{ color: "var(--alba-accent)" }}>{waveletGains[idx].toFixed(2)}×</span>
                      </span>
                      <input
                        type="range"
                        min={0.3}
                        max={2.2}
                        step={0.02}
                        value={waveletGains[idx]}
                        onChange={(e) => {
                          markAiDirty("sculpt.gains");
                          const next: [number, number, number, number, number] = [...waveletGains] as [number, number, number, number, number];
                          next[idx] = Number(e.target.value);
                          setWaveletGains(next);
                        }}
                        className="alba-range"
                      />
                    </label>
                  ))}
                </div>
              </div>

              {/* 沙盒像素公式 VM（底层 JSON AST 默认收起，保持界面清爽） */}
              <div className="space-y-2 rounded-xl border p-3" style={{ background: "var(--alba-surface)", borderColor: "var(--alba-border)" }}>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <label className="flex items-center gap-1.5 font-semibold">
                    <input type="checkbox" className="accent-[var(--alba-accent)]" checked={enablePixelVm} onChange={(e) => { markAiDirty("pixels.toggle"); setEnablePixelVm(e.target.checked); }} />
                    分区色彩塑形与自定义滤镜
                  </label>
                  <div className="flex flex-wrap items-center gap-1">
                    {PIXEL_VM_TEMPLATES.map((tpl) => (
                      <button
                        key={tpl.id}
                        type="button"
                        onClick={() => {
                          markAiDirty("pixels.toggle");
                          markAiDirty("pixels.space");
                          markAiDirty("pixels.opacity");
                          markAiDirty("pixels.delta");
                          setEnablePixelVm(true);
                          setVmSpace(tpl.space);
                          setVmOpacity(tpl.opacity);
                          setVmJsonText(JSON.stringify(tpl.delta, null, 2));
                          setVmError(null);
                        }}
                        className="rounded border px-2 py-0.5 text-[9px]"
                        style={{ background: "var(--alba-panel)", borderColor: "var(--alba-border)" }}
                      >
                        {tpl.label}
                      </button>
                    ))}
                  </div>
                </div>
                <div className="grid grid-cols-2 gap-3 text-[10px]">
                  <label className="flex flex-col gap-1">
                    <span>色彩模式</span>
                    <select
                      value={vmSpace}
                      onChange={(e) => { markAiDirty("pixels.space"); setVmSpace(e.target.value as "Rgb" | "OkLab"); }}
                      className="rounded border px-2 py-1"
                      style={{ background: "var(--alba-panel)", borderColor: "var(--alba-border)" }}
                    >
                      <option value="OkLab">自然感知色彩</option>
                      <option value="Rgb">标准色彩</option>
                    </select>
                  </label>
                  <label className="flex flex-col gap-1">
                    <span>混合强度 {Math.round(vmOpacity * 100)}%</span>
                    <input type="range" className="alba-range" min={0} max={1} step={0.05} value={vmOpacity} onChange={(e) => { markAiDirty("pixels.opacity"); setVmOpacity(Number(e.target.value)); }} />
                  </label>
                </div>
                <div>
                  <button
                    type="button"
                    data-testid="toggle-vm-ast-btn"
                    onClick={() => setShowVmAst((v) => !v)}
                    className="rounded border px-2 py-0.5 text-[9.5px] font-medium"
                    style={{
                      background: "var(--alba-panel)",
                      borderColor: "var(--alba-border)",
                      color: "var(--alba-muted)",
                    }}
                  >
                    {showVmAst ? "▾ " : "▸ "}高级参数代码（专家选项）
                  </button>
                  {showVmAst && (
                    <textarea
                      rows={5}
                      data-testid="vm-ast-textarea"
                      value={vmJsonText}
                      onChange={(e) => { markAiDirty("pixels.delta"); setVmJsonText(e.target.value); }}
                      className="mt-1.5 w-full rounded border p-2 font-mono text-[10px] outline-none"
                      style={{ background: "var(--alba-panel)", borderColor: "var(--alba-border)", color: "var(--alba-text)" }}
                    />
                  )}
                </div>
                {vmError && <div className="text-[10px]" style={{ color: "var(--alba-danger)" }}>{vmError}</div>}
              </div>

              {/* 执行按钮与真实预览展示 */}
              <div className="flex flex-wrap items-center justify-between gap-2">
                <label className="flex items-center gap-1.5 text-[10px]">
                  <input type="checkbox" checked={aiSaveSidecar} onChange={(e) => setAiSaveSidecar(e.target.checked)} />
                  预览时同时保存修图方案
                </label>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    data-testid="apply-aiprogram-branch-btn"
                    onClick={() => {
                      const { program, err } = buildDraftAiProgram();
                      if (err) {
                        setVmError(err);
                        return;
                      }
                      onUpdateAiProgram(program);
                      onToast("已将光影重塑效果应用到当前版本（将随保存与导出生效）");
                    }}
                    className="rounded-lg border px-3 py-1.5 text-[10px] font-medium"
                    style={{ borderColor: "var(--alba-accent)", color: "var(--alba-accent)" }}
                  >
                    应用到当前版本
                  </button>
                  <button
                    type="button"
                    data-testid="run-aiprogram-btn"
                    disabled={aiProgBusy}
                    onClick={handleRunAiProgram}
                    className="flex items-center gap-1.5 rounded-lg px-4 py-2 text-[11px] font-semibold disabled:opacity-50"
                    style={{ background: "var(--alba-accent)", color: "var(--alba-accent-fg)" }}
                  >
                    <Play size={12} />
                    {aiProgBusy ? "正在生成预览…" : `预览当前照片 (${activePhoto.filename})`}
                  </button>
                </div>
              </div>

              {renderErrorBanner(aiProgError, () => void handleRunAiProgram())}

              {aiProgResult && (
                <div
                  className="space-y-2 rounded-xl border p-3"
                  style={{
                    borderColor: aiProgResult.stale ? "var(--alba-border-strong)" : "var(--alba-ok)",
                    background: "rgba(88,184,122,0.08)",
                    opacity: aiProgResult.stale ? 0.72 : 1,
                  }}
                >
                  <div className="flex items-center justify-between gap-2 font-medium">
                    <span className="flex items-center gap-1.5">
                      {aiProgResult.stale ? (
                        <span className="rounded px-1.5 py-0.5 text-[9px]" style={{ background: "rgba(224,90,79,0.2)", color: "#ffb4ad" }}>
                          旧结果
                        </span>
                      ) : (
                        <CheckCircle2 size={14} style={{ color: "var(--alba-ok)" }} />
                      )}
                      {aiProgResult.summary}
                    </span>
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-[10px]">{aiProgResult.elapsed_ms.toFixed(0)} ms</span>
                      {onShowBakedPreview && (
                        <button
                          type="button"
                          onClick={() => {
                            onShowBakedPreview(aiProgResult.preview_data_url, `光影重塑预览 · ${aiProgResult.summary}`);
                            onClose();
                          }}
                          className="rounded border px-2 py-0.5 text-[10px]"
                          style={{ borderColor: "var(--alba-accent)", color: "var(--alba-accent)" }}
                        >
                          在主画布查看
                        </button>
                      )}
                    </div>
                  </div>
                  <img
                    src={aiProgResult.preview_data_url}
                    alt="光影重塑预览图"
                    className="max-h-56 w-full rounded-lg border object-contain"
                    style={{ background: "#111", borderColor: "var(--alba-border)" }}
                  />
                </div>
              )}
            </div>
          )}

          {/* ── TAB 4: 千图千面批修 + 系列连续性 + 自动策展 + 联机监控暗房 ── */}
          {tab === "batch" && (
            <div className="space-y-3.5">
              {/* 4.1 千图千面 */}
              <div className="space-y-2.5 rounded-xl border p-3.5" style={{ background: "var(--alba-surface)", borderColor: "var(--alba-border)" }}>
                <div className="font-semibold">1. 智能批量精修（按片定制风格）</div>
                <div className="grid grid-cols-2 gap-2">
                  <div className="flex items-center gap-1">
                    <input
                      type="text"
                      value={batchFolder}
                      onChange={(e) => setBatchFolder(e.target.value)}
                      placeholder="输入照片文件夹（只读）…"
                      className="min-w-0 flex-1 rounded border px-2 py-1 font-mono text-[10px]"
                      style={{ background: "var(--alba-panel)", borderColor: "var(--alba-border)" }}
                    />
                    {albaBridge.isDesktop() && (
                      <button
                        type="button"
                        onClick={async () => {
                          const d = await albaBridge.pickRawFolder();
                          if (d) setBatchFolder(d);
                        }}
                        className="rounded border px-2 py-1 text-[10px]"
                        style={{ borderColor: "var(--alba-border-strong)" }}
                      >
                        <FolderOpen size={11} />
                      </button>
                    )}
                  </div>
                  <div className="flex items-center gap-1">
                    <input
                      type="text"
                      value={batchOutDir}
                      onChange={(e) => setBatchOutDir(e.target.value)}
                      placeholder="输出文件夹…"
                      className="min-w-0 flex-1 rounded border px-2 py-1 font-mono text-[10px]"
                      style={{ background: "var(--alba-panel)", borderColor: "var(--alba-border)" }}
                    />
                    {albaBridge.isDesktop() && (
                      <button
                        type="button"
                        onClick={async () => {
                          const d = await albaBridge.pickExportFolder();
                          if (d) setBatchOutDir(d);
                        }}
                        className="rounded border px-2 py-1 text-[10px]"
                        style={{ borderColor: "var(--alba-border-strong)" }}
                      >
                        <FolderOpen size={11} />
                      </button>
                    )}
                  </div>
                </div>
                <div className="grid grid-cols-[1fr_1fr_auto] items-end gap-2.5">
                  <label className="flex flex-col gap-1 text-[10px]">
                    <span>风格自由度 ({Math.round(diversity * 100)}%)</span>
                    <input type="range" min={0} max={1} step={0.05} value={diversity} onChange={(e) => setDiversity(Number(e.target.value))} className="alba-range w-full" />
                  </label>
                  <label className="flex flex-col gap-1 text-[10px]">
                    <span>偏好风格</span>
                    <select
                      value={activePersona}
                      onChange={(e) => setActivePersona(e.target.value)}
                      className="rounded border px-2 py-1"
                      style={{ background: "var(--alba-panel)", borderColor: "var(--alba-border)" }}
                    >
                      {PERSONAS.map((p) => (
                        <option key={p.id} value={p.id}>{p.name}</option>
                      ))}
                    </select>
                  </label>
                  <button
                    type="button"
                    disabled={batchBusy}
                    onClick={handleRunHeteroBatch}
                    className="flex items-center gap-1 rounded-lg px-3.5 py-1.5 text-[11px] font-semibold disabled:opacity-50"
                    style={{ background: "var(--alba-accent)", color: "var(--alba-accent-fg)" }}
                  >
                    <Sparkles size={12} />
                    {batchBusy ? "处理中…" : "开始批量精修"}
                  </button>
                </div>
                <div className="flex flex-wrap items-center justify-between gap-2 text-[10px]">
                  <label className="flex items-center gap-1.5" style={{ color: "var(--alba-muted)" }}>
                    <input
                      type="checkbox"
                      data-testid="hetero-batch-trial16-checkbox"
                      checked={batchTrialLimit16}
                      onChange={(e) => setBatchTrialLimit16(e.target.checked)}
                    />
                    <span>仅试处理前 16 张（不勾选则处理整个文件夹）</span>
                  </label>
                </div>
                {renderErrorBanner(batchErr, () => void handleRunHeteroBatch())}
                {batchResult && (
                  <div className="rounded-lg border p-2 text-[10px]" style={{ borderColor: "var(--alba-ok)", background: "rgba(88,184,122,0.1)" }}>
                    发现 {batchResult.discovered_count ?? batchResult.total} 张 / 已处理 {batchResult.total} 张（成功 {batchResult.succeeded} · 失败 {batchResult.failed}）· 风格差异度 {batchResult.style_spread_rms.toFixed(4)} · {batchResult.total_ms.toFixed(0)} ms
                  </div>
                )}
              </div>

              {/* 4.2 跨机位系列光影统一 & 故事自动策展 */}
              <div className="space-y-2.5 rounded-xl border p-3.5" style={{ background: "var(--alba-surface)", borderColor: "var(--alba-border)" }}>
                <div className="flex items-center justify-between">
                  <span className="font-semibold">2. 组图色调统一与自动挑图</span>
                  <span className="text-[10px]" style={{ color: "var(--alba-muted)" }}>已勾选 {seriesSelectedIds.length} 张</span>
                </div>
                <div className="flex flex-wrap gap-1" data-testid="hyperlab-series-selector">
                  {selectablePhotos
                    .slice(0, 14)
                    .map((p) => {
                      const picked = seriesSelectedIds.includes(p.id);
                      return (
                        <button
                          key={p.id}
                          type="button"
                          onClick={() =>
                            setSeriesSelectedIds((prev) =>
                              picked ? prev.filter((x) => x !== p.id) : [...prev, p.id],
                            )
                          }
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
                <div className="grid grid-cols-2 gap-2.5">
                  <div className="space-y-1.5 rounded-lg border p-2.5" style={{ background: "var(--alba-panel)", borderColor: "var(--alba-border)" }}>
                    <div className="flex items-center justify-between">
                      <span className="font-medium">组图色调统一</span>
                      <button
                        type="button"
                        disabled={seriesBusy}
                        onClick={handleRunSeriesContinuity}
                        className="rounded px-2.5 py-1 text-[10px] font-semibold"
                        style={{ background: "var(--alba-accent-soft)", color: "var(--alba-accent)" }}
                      >
                        {seriesBusy ? "统一中…" : "统一组图色调"}
                      </button>
                    </div>
                    {renderErrorBanner(seriesError, () => void handleRunSeriesContinuity())}
                    {seriesResult && (
                      <div className="space-y-1 text-[10px]" style={{ color: seriesResult.stale ? "var(--alba-muted)" : "var(--alba-ok)" }}>
                        <div>
                          {seriesResult.stale ? "[旧结果] " : ""}
                          {seriesResult.summary}
                        </div>
                      </div>
                    )}
                  </div>

                  <div className="space-y-1.5 rounded-lg border p-2.5" style={{ background: "var(--alba-panel)", borderColor: "var(--alba-border)" }}>
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-medium">自动挑图与排序（选 {curateTargetCount} 张）</span>
                      <div className="flex items-center gap-1.5">
                        <input
                          type="range"
                          min={2}
                          max={9}
                          value={curateTargetCount}
                          onChange={(e) => setCurateTargetCount(Number(e.target.value))}
                          className="alba-range w-16"
                        />
                        <button
                          type="button"
                          disabled={curateBusy}
                          onClick={handleRunCurateStory}
                          className="rounded px-2.5 py-1 text-[10px] font-semibold"
                          style={{ background: "var(--alba-accent-soft)", color: "var(--alba-accent)" }}
                        >
                          {curateBusy ? "挑图中…" : "自动挑图"}
                        </button>
                      </div>
                    </div>
                    {renderErrorBanner(curateError, () => void handleRunCurateStory())}
                    {curateResult && (
                      <div className="space-y-0.5 text-[10px]" style={{ color: curateResult.stale ? "var(--alba-muted)" : "var(--alba-ok)" }}>
                        <div>
                          {curateResult.stale ? "[旧结果] " : ""}
                          {curateResult.sequence_summary}
                        </div>
                        {curateResult.narrative_arc?.map((line, i) => (
                          <div key={i} className="font-mono text-[9px]" style={{ color: "var(--alba-muted)" }}>
                            {line}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              </div>

              {/* 4.3 联机监控暗房 */}
              <div className="space-y-2.5 rounded-xl border p-3.5" style={{ background: "var(--alba-surface)", borderColor: watchStatus.running ? "var(--alba-ok)" : "var(--alba-border)" }}>
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <Radio size={14} style={{ color: watchStatus.running ? "var(--alba-ok)" : "var(--alba-muted)" }} />
                    <div>
                      <div className="font-semibold">3. 自动监控文件夹（拍完即自动出片）</div>
                      <div className="text-[10px]" style={{ color: "var(--alba-muted)" }}>
                        监控指定文件夹的新照片，自动套用修图流程方案并导出到目标文件夹
                      </div>
                    </div>
                  </div>
                  <button
                    type="button"
                    disabled={watchBusy}
                    onClick={handleToggleWatchFolder}
                    className="flex items-center gap-1 rounded-lg px-3 py-1.5 text-[10px] font-semibold"
                    style={{
                      background: watchStatus.running ? "rgba(224,90,79,0.2)" : "var(--alba-accent)",
                      color: watchStatus.running ? "#ff8b82" : "var(--alba-accent-fg)",
                    }}
                  >
                    {watchStatus.running ? <Square size={10} /> : <Play size={10} />}
                    {watchStatus.running ? "停止监控" : "开启监控"}
                  </button>
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <div className="flex items-center gap-1">
                    <input
                      type="text"
                      value={watchInputDir}
                      onChange={(e) => setWatchInputDir(e.target.value)}
                      placeholder="监控输入文件夹…"
                      className="min-w-0 flex-1 rounded border px-2 py-1 font-mono text-[10px]"
                      style={{ background: "var(--alba-panel)", borderColor: "var(--alba-border)" }}
                    />
                    {albaBridge.isDesktop() && (
                      <button
                        type="button"
                        onClick={async () => {
                          const d = await albaBridge.pickRawFolder();
                          if (d) setWatchInputDir(d);
                        }}
                        className="rounded border px-2 py-1 text-[10px]"
                        style={{ borderColor: "var(--alba-border-strong)" }}
                      >
                        <FolderOpen size={11} />
                      </button>
                    )}
                  </div>
                  <div className="flex items-center gap-1">
                    <input
                      type="text"
                      value={watchOutputDir}
                      onChange={(e) => setWatchOutputDir(e.target.value)}
                      placeholder="自动输出文件夹…"
                      className="min-w-0 flex-1 rounded border px-2 py-1 font-mono text-[10px]"
                      style={{ background: "var(--alba-panel)", borderColor: "var(--alba-border)" }}
                    />
                    {albaBridge.isDesktop() && (
                      <button
                        type="button"
                        onClick={async () => {
                          const d = await albaBridge.pickExportFolder();
                          if (d) setWatchOutputDir(d);
                        }}
                        className="rounded border px-2 py-1 text-[10px]"
                        style={{ borderColor: "var(--alba-border-strong)" }}
                      >
                        <FolderOpen size={11} />
                      </button>
                    )}
                  </div>
                </div>
                {renderErrorBanner(watchError, () => void handleToggleWatchFolder())}
                {watchStatus.running && (
                  <div className="space-y-0.5 font-mono text-[10px]" style={{ color: "var(--alba-ok)" }}>
                    <div>
                      ● 运行中 · 成功 {watchStatus.succeeded_count ?? watchStatus.processed_count} 张
                      {typeof watchStatus.failed_count === "number" ? ` · 失败 ${watchStatus.failed_count}` : ""}
                      {typeof watchStatus.skipped_count === "number" ? ` · 跳过 ${watchStatus.skipped_count}` : ""}
                      {watchStatus.input_dir ? ` · 监控：${watchStatus.input_dir}` : ""}
                    </div>
                    {watchStatus.last_error && (
                      <div style={{ color: "#ffb4ad" }}>最近错误：{watchStatus.last_error}</div>
                    )}
                  </div>
                )}
              </div>
            </div>
          )}

          {/* ── TAB 5: 个人美学 DNA 6 维雷达图 & 规范 `.alba-flow.json` v2 工作流包 ── */}
          {tab === "dna" && (
            <div className="space-y-4">
              <div className="grid grid-cols-[285px_1fr] gap-4">
                {/* 左侧：SVG 6 维美学 DNA 雷达图（双多边形：个人偏好 + 本图当前配方） */}
                <div
                  className="flex flex-col items-center justify-between rounded-xl border p-3.5"
                  style={{ background: "var(--alba-surface)", borderColor: "var(--alba-border)" }}
                >
                  <div className="flex w-full items-center justify-between">
                    <span className="font-semibold">个人风格偏好图</span>
                    <span className="font-mono text-[9px]" style={{ color: "var(--alba-accent)" }}>
                      {personalTaste.sampleCount} 张 · {DNA_SCENE_OFFSETS[dnaScene].label}
                    </span>
                  </div>

                  {/* 场景切换胶囊 */}
                  <div className="mt-2 grid w-full grid-cols-4 gap-1">
                    {(Object.keys(DNA_SCENE_OFFSETS) as DnaSceneContext[]).map((sc) => (
                      <button
                        key={sc}
                        type="button"
                        onClick={() => setDnaScene(sc)}
                        className="rounded border py-0.5 text-[10px]"
                        style={{
                          background: dnaScene === sc ? "var(--alba-accent-soft)" : "var(--alba-panel)",
                          borderColor: dnaScene === sc ? "var(--alba-accent)" : "var(--alba-border)",
                          color: dnaScene === sc ? "var(--alba-accent)" : "var(--alba-muted)",
                        }}
                      >
                        {DNA_SCENE_OFFSETS[sc].label}
                      </button>
                    ))}
                  </div>

                  {/* SVG 6 轴雷达图 */}
                  <svg viewBox="0 0 240 220" className="my-2 h-[196px] w-[220px]" data-testid="aesthetic-dna-radar">
                    {[0.25, 0.5, 0.75, 1.0].map((lvl) => {
                      const pts = RADAR_AXES.map((_, i) => {
                        const a = -Math.PI / 2 + (i * 2 * Math.PI) / 6;
                        return `${(120 + Math.cos(a) * 76 * lvl).toFixed(1)},${(110 + Math.sin(a) * 76 * lvl).toFixed(1)}`;
                      }).join(" ");
                      return (
                        <polygon
                          key={lvl}
                          points={pts}
                          fill="none"
                          stroke="rgba(255,255,255,0.1)"
                          strokeWidth={1}
                        />
                      );
                    })}
                    {RADAR_AXES.map((axis, i) => {
                      const a = -Math.PI / 2 + (i * 2 * Math.PI) / 6;
                      const x2 = 120 + Math.cos(a) * 76;
                      const y2 = 110 + Math.sin(a) * 76;
                      const lx = 120 + Math.cos(a) * 96;
                      const ly = 110 + Math.sin(a) * 94;
                      return (
                        <g key={axis}>
                          <line x1="120" y1="110" x2={x2} y2={y2} stroke="rgba(255,255,255,0.12)" strokeWidth={1} />
                          <text
                            x={lx}
                            y={ly + 3}
                            textAnchor="middle"
                            fontSize={9}
                            fill="var(--alba-muted)"
                          >
                            {axis}
                          </text>
                        </g>
                      );
                    })}
                    {/* 当前照片实时特征（青色虚线） */}
                    <polygon
                      points={currentPhotoAxes
                        .map((val, i) => {
                          const a = -Math.PI / 2 + (i * 2 * Math.PI) / 6;
                          return `${(120 + Math.cos(a) * 76 * val).toFixed(1)},${(110 + Math.sin(a) * 76 * val).toFixed(1)}`;
                        })
                        .join(" ")}
                      fill="rgba(95,168,211,0.14)"
                      stroke="#5fa8d3"
                      strokeDasharray="4 2"
                      strokeWidth={1.5}
                    />
                    {/* 个人偏好（琥珀色实线） */}
                    <polygon
                      points={radarValues
                        .map((val, i) => {
                          const a = -Math.PI / 2 + (i * 2 * Math.PI) / 6;
                          return `${(120 + Math.cos(a) * 76 * val).toFixed(1)},${(110 + Math.sin(a) * 76 * val).toFixed(1)}`;
                        })
                        .join(" ")}
                      fill="rgba(226,180,120,0.24)"
                      stroke="#e2b478"
                      strokeWidth={2}
                    />
                    {radarValues.map((val, i) => {
                      const a = -Math.PI / 2 + (i * 2 * Math.PI) / 6;
                      return (
                        <circle
                          key={i}
                          cx={120 + Math.cos(a) * 76 * val}
                          cy={110 + Math.sin(a) * 76 * val}
                          r={3.2}
                          fill="#f5c47c"
                          stroke="#18181a"
                          strokeWidth={1}
                        />
                      );
                    })}
                  </svg>

                  <div className="mb-1.5 flex w-full items-center justify-center gap-3 text-[9px]" style={{ color: "var(--alba-muted)" }}>
                    <span className="flex items-center gap-1">
                      <span className="inline-block h-2 w-2 rounded-full" style={{ background: "#e2b478" }} />
                      已学习的个人偏好
                    </span>
                    <span className="flex items-center gap-1">
                      <span className="inline-block h-2 w-2 rounded-full" style={{ background: "#5fa8d3" }} />
                      当前照片特征
                    </span>
                  </div>

                  <p className="m-0 mb-2 text-center text-[9px] leading-snug" style={{ color: "var(--alba-subtle)" }}>
                    {personalTaste.summary}
                  </p>

                  {/* 反茧房探索比例滑块（真实驱动 Tab 1 流派重排） */}
                  <div className="w-full space-y-1 border-t pt-2" style={{ borderColor: "var(--alba-border)" }}>
                    <div className="flex items-center justify-between text-[10px]">
                      <span>风格自由度（联动风格排序）</span>
                      <span className="font-mono font-semibold" style={{ color: "var(--alba-accent)" }}>
                        {explorationRate}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={100}
                      step={5}
                      value={explorationRate}
                      onChange={(e) => setExplorationRate(Number(e.target.value))}
                      className="alba-range w-full"
                    />
                  </div>
                </div>

                {/* 右侧：4 种风格人格一键热切 + 规范 `.alba-flow.json` v2 工作流包 */}
                <div className="flex flex-col justify-between gap-3">
                  <div className="grid grid-cols-2 gap-2.5">
                    {PERSONAS.map((p) => {
                      const active = activePersona === p.id;
                      return (
                        <button
                          key={p.id}
                          type="button"
                          onClick={() => {
                            setActivePersona(p.id);
                            onToast(`已切换偏好风格：${p.name}`);
                          }}
                          className="rounded-xl border p-3 text-left transition-colors"
                          style={{
                            background: active ? "var(--alba-accent-soft)" : "var(--alba-surface)",
                            borderColor: active ? "var(--alba-accent)" : "var(--alba-border)",
                          }}
                        >
                          <div className="flex items-center justify-between">
                            <span className="font-semibold">{p.name}</span>
                            {active && <Wand2 size={12} style={{ color: "var(--alba-accent)" }} />}
                          </div>
                          <div className="mt-1 text-[10px]" style={{ color: "var(--alba-muted)" }}>
                            {p.summary}
                          </div>
                          <div className="mt-1.5 font-mono text-[9px]" style={{ color: "var(--alba-subtle)" }}>
                            冷暖 {p.warmth >= 0 ? "+" : ""}{p.warmth} · 反差 {p.contrast >= 0 ? "+" : ""}{p.contrast} · 氛围 {p.atmosphere}
                          </div>
                        </button>
                      );
                    })}
                  </div>

                  <div
                    className="space-y-2.5 rounded-xl border p-3.5"
                    style={{ background: "var(--alba-surface)", borderColor: "var(--alba-border-strong)" }}
                  >
                    <div>
                      <div className="font-semibold">修图流程方案</div>
                      <div className="mt-0.5 text-[10px]" style={{ color: "var(--alba-muted)" }}>
                        将当前调色参数、胶片镜头质感与光影重塑打包保存，方便在其他照片或自动监控文件夹中一键复用。
                      </div>
                    </div>
                    <div className="flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        data-testid="export-alba-flow-btn"
                        onClick={handleExportFlow}
                        className="flex items-center gap-1.5 rounded-md border px-3 py-1.5 text-[10px] font-medium"
                        style={{ borderColor: "var(--alba-border-strong)" }}
                      >
                        <Download size={11} /> 导出修图流程方案
                      </button>
                      <label
                        className="flex cursor-pointer items-center gap-1.5 rounded-md border px-3 py-1.5 text-[10px] font-medium"
                        style={{ borderColor: "var(--alba-border-strong)", color: "var(--alba-text)" }}
                      >
                        <Upload size={11} /> 导入修图流程方案
                        <input
                          type="file"
                          accept=".json,.alba-flow.json"
                          className="hidden"
                          onChange={(e) => {
                            const f = e.target.files?.[0];
                            if (f) handleImportFlow(f);
                            e.currentTarget.value = "";
                          }}
                        />
                      </label>
                      {albaBridge.isDesktop() && (
                        <button
                          type="button"
                          data-testid="run-workflow-desktop-btn"
                          disabled={flowRunBusy}
                          onClick={() => void handleRunWorkflowOnActivePhoto()}
                          className="flex items-center gap-1.5 rounded-md px-3 py-1.5 text-[10px] font-semibold disabled:opacity-50"
                          style={{ background: "var(--alba-accent)", color: "var(--alba-accent-fg)" }}
                        >
                          <Play size={11} />
                          {flowRunBusy ? "执行中…" : "应用到当前照片"}
                        </button>
                      )}
                    </div>
                    {renderErrorBanner(flowRunError, () => void handleRunWorkflowOnActivePhoto())}
                    {flowRunResult && (
                      <div className="rounded-lg border p-2 text-[10px]" style={{ borderColor: "var(--alba-ok)", background: "rgba(88,184,122,0.1)" }}>
                        修图流程方案已执行完成（{flowRunResult.width}×{flowRunResult.height} · {flowRunResult.elapsed_ms.toFixed(0)} ms）→ {flowRunResult.output_path}
                      </div>
                    )}
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
