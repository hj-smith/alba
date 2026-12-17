export type ToneMapperMode = "agx" | "sigmoid" | "filmic" | "neutral";

export type LutPresetId =
  | "none"
  | "kodak-2383"
  | "classic-chrome"
  | "alpine-dawn"
  | "velvia-deep"
  | "leica-mono";

// ── 4 通道色调曲线（RGB / R / G / B） ──
export type ToneCurveChannel = "rgb" | "red" | "green" | "blue";

export interface CurvePoint {
  x: number; // 0..1
  y: number; // 0..1
}

export interface ToneCurveConfig {
  rgb: CurvePoint[];
  red: CurvePoint[];
  green: CurvePoint[];
  blue: CurvePoint[];
}

export const DEFAULT_TONE_CURVE: ToneCurveConfig = {
  rgb: [
    { x: 0, y: 0 },
    { x: 1, y: 1 },
  ],
  red: [
    { x: 0, y: 0 },
    { x: 1, y: 1 },
  ],
  green: [
    { x: 0, y: 0 },
    { x: 1, y: 1 },
  ],
  blue: [
    { x: 0, y: 0 },
    { x: 1, y: 1 },
  ],
};

// ── 8 色 OkLCh HSL ──
export type HslColorId =
  | "red"
  | "orange"
  | "yellow"
  | "green"
  | "aqua"
  | "blue"
  | "purple"
  | "magenta";

export interface HslChannelValue {
  hue: number; // -100 .. +100
  sat: number; // -100 .. +100
  lum: number; // -100 .. +100
}

export type HslConfig = Record<HslColorId, HslChannelValue>;

export const HSL_COLOR_ORDER: HslColorId[] = [
  "red",
  "orange",
  "yellow",
  "green",
  "aqua",
  "blue",
  "purple",
  "magenta",
];

export const DEFAULT_HSL_CHANNEL: HslChannelValue = { hue: 0, sat: 0, lum: 0 };

export const DEFAULT_HSL: HslConfig = {
  red: { hue: 0, sat: 0, lum: 0 },
  orange: { hue: 0, sat: 0, lum: 0 },
  yellow: { hue: 0, sat: 0, lum: 0 },
  green: { hue: 0, sat: 0, lum: 0 },
  aqua: { hue: 0, sat: 0, lum: 0 },
  blue: { hue: 0, sat: 0, lum: 0 },
  purple: { hue: 0, sat: 0, lum: 0 },
  magenta: { hue: 0, sat: 0, lum: 0 },
};

// ── 3-Way 色彩分级色轮 ──
export interface ColorWheelValue {
  hue: number; // 0 .. 360 deg
  sat: number; // 0 .. 100
  lum: number; // -100 .. +100
}

export interface ColorGradingConfig {
  shadows: ColorWheelValue;
  midtones: ColorWheelValue;
  highlights: ColorWheelValue;
  global: ColorWheelValue;
  balance: number; // -100 .. +100
  blending: number; // 0 .. 100
}

export const DEFAULT_COLOR_WHEEL: ColorWheelValue = { hue: 0, sat: 0, lum: 0 };

export const DEFAULT_COLOR_GRADING: ColorGradingConfig = {
  shadows: { hue: 0, sat: 0, lum: 0 },
  midtones: { hue: 0, sat: 0, lum: 0 },
  highlights: { hue: 0, sat: 0, lum: 0 },
  global: { hue: 0, sat: 0, lum: 0 },
  balance: 0,
  blending: 50,
};

// ── 细节与质感 ──
export interface DetailConfig {
  clarity: number; // -100 .. +100
  texture: number; // -100 .. +100
  dehaze: number; // -100 .. +100
  sharpening: number; // 0 .. 150
  sharpenRadius: number; // 0.5 .. 3.0
  sharpenMasking: number; // 0 .. 100
  denoiseLuma: number; // 0 .. 100
  denoiseColor: number; // 0 .. 100
}

export const DEFAULT_DETAIL: DetailConfig = {
  clarity: 0,
  texture: 0,
  dehaze: 0,
  sharpening: 0,
  sharpenRadius: 1.0,
  sharpenMasking: 20,
  denoiseLuma: 0,
  denoiseColor: 0,
};

// ── 光学效果（裁切后暗角 + 银盐颗粒） ──
export interface EffectsConfig {
  vignetteAmount: number; // -100 .. +100
  vignetteMidpoint: number; // 0 .. 100
  vignetteRoundness: number; // -100 .. +100
  vignetteFeather: number; // 0 .. 100
  grainAmount: number; // 0 .. 100
  grainSize: number; // 1 .. 100
  grainRoughness: number; // 0 .. 100
}

export const DEFAULT_EFFECTS: EffectsConfig = {
  vignetteAmount: 0,
  vignetteMidpoint: 50,
  vignetteRoundness: 0,
  vignetteFeather: 50,
  grainAmount: 0,
  grainSize: 35,
  grainRoughness: 50,
};

// ── 几何变换与裁切 ──
export type CropAspectPreset =
  | "free"
  | "original"
  | "3:2"
  | "16:9"
  | "4:5"
  | "1:1"
  | "2.39:1";

export interface CropRect {
  x: number; // 0..1
  y: number; // 0..1
  w: number; // 0.05..1
  h: number; // 0.05..1
}

export interface GeometryConfig {
  crop: CropRect;
  aspectRatio: CropAspectPreset;
  straightenDeg: number; // -45 .. +45
  perspectiveV: number; // -100 .. +100
  perspectiveH: number; // -100 .. +100
  flipH: boolean;
  flipV: boolean;
}

export const DEFAULT_GEOMETRY: GeometryConfig = {
  crop: { x: 0, y: 0, w: 1, h: 1 },
  aspectRatio: "original",
  straightenDeg: 0,
  perspectiveV: 0,
  perspectiveH: 0,
  flipH: false,
  flipV: false,
};

// ── 局部调整蒙版（最多 8 层实时 GPU 叠加） ──
export type LocalMaskKind =
  | "linear"
  | "radial"
  | "luma_range"
  | "color_range"
  | "ai_sky"
  | "ai_subject";

export interface MaskAdjustments {
  exposureEv: number; // -4 .. +4
  contrast: number; // -100 .. +100
  highlights: number; // -100 .. +100
  shadows: number; // -100 .. +100
  tempOffset: number; // -100 .. +100
  tintOffset: number; // -100 .. +100
  saturation: number; // -100 .. +100
  clarity: number; // -100 .. +100
}

export const DEFAULT_MASK_ADJUSTMENTS: MaskAdjustments = {
  exposureEv: 0,
  contrast: 0,
  highlights: 0,
  shadows: 0,
  tempOffset: 0,
  tintOffset: 0,
  saturation: 0,
  clarity: 0,
};

export interface LocalMaskLayer {
  id: string;
  name: string;
  kind: LocalMaskKind;
  enabled: boolean;
  invert: boolean;
  opacity: number; // 0..100
  // linear (归一化图像坐标 0..1)
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  // radial (归一化图像坐标 0..1)
  cx: number;
  cy: number;
  rx: number;
  ry: number;
  angleDeg: number;
  feather: number; // 0..100
  // luma_range (0..100)
  lumaMin: number;
  lumaMax: number;
  lumaFeather: number;
  // color_range
  targetHue: number; // 0..360
  hueTolerance: number; // 5..120
  minSat: number; // 0..100
  colorFeather: number; // 0..100
  // 局部参数
  adjustments: MaskAdjustments;
}

// ── 污点消除（最多 16 个实时 GPU 斑点修复/仿制） ──
export type SpotHealMode = "heal" | "clone";

export interface SpotHealPoint {
  id: string;
  mode: SpotHealMode;
  x: number; // 目标中心 0..1
  y: number;
  srcX: number; // 采样源中心 0..1
  srcY: number;
  radius: number; // 归一化短边比例 0.005..0.15
  feather: number; // 0..100
  opacity: number; // 0..100
}

// ── 完整显影配方 ──
export interface DevelopRecipe {
  exposureEv: number; // -4.0 .. +4.0
  contrast: number; // -100 .. +100
  highlights: number; // -100 .. +100
  shadows: number; // -100 .. +100
  whites: number; // -100 .. +100
  blacks: number; // -100 .. +100
  tempOffset: number; // -100 .. +100 (relative Kelvin shift)
  tintOffset: number; // -100 .. +100 (Green - / Magenta +)
  vibrance: number; // -100 .. +100 (OkLCh chroma-protected)
  saturation: number; // -100 .. +100 (OkLCh chroma scale)
  toneMapper: ToneMapperMode;
  lutId: LutPresetId;
  lutStrength: number; // 0 .. 100
  toneCurve: ToneCurveConfig;
  hsl: HslConfig;
  colorGrading: ColorGradingConfig;
  detail: DetailConfig;
  effects: EffectsConfig;
  geometry: GeometryConfig;
  masks: LocalMaskLayer[];
  spots: SpotHealPoint[];
}

export function cloneDefaultRecipe(): DevelopRecipe {
  return {
    exposureEv: 0,
    contrast: 0,
    highlights: 0,
    shadows: 0,
    whites: 0,
    blacks: 0,
    tempOffset: 0,
    tintOffset: 0,
    vibrance: 0,
    saturation: 0,
    toneMapper: "agx",
    lutId: "none",
    lutStrength: 0,
    toneCurve: {
      rgb: [
        { x: 0, y: 0 },
        { x: 1, y: 1 },
      ],
      red: [
        { x: 0, y: 0 },
        { x: 1, y: 1 },
      ],
      green: [
        { x: 0, y: 0 },
        { x: 1, y: 1 },
      ],
      blue: [
        { x: 0, y: 0 },
        { x: 1, y: 1 },
      ],
    },
    hsl: {
      red: { ...DEFAULT_HSL_CHANNEL },
      orange: { ...DEFAULT_HSL_CHANNEL },
      yellow: { ...DEFAULT_HSL_CHANNEL },
      green: { ...DEFAULT_HSL_CHANNEL },
      aqua: { ...DEFAULT_HSL_CHANNEL },
      blue: { ...DEFAULT_HSL_CHANNEL },
      purple: { ...DEFAULT_HSL_CHANNEL },
      magenta: { ...DEFAULT_HSL_CHANNEL },
    },
    colorGrading: {
      shadows: { ...DEFAULT_COLOR_WHEEL },
      midtones: { ...DEFAULT_COLOR_WHEEL },
      highlights: { ...DEFAULT_COLOR_WHEEL },
      global: { ...DEFAULT_COLOR_WHEEL },
      balance: 0,
      blending: 50,
    },
    detail: { ...DEFAULT_DETAIL },
    effects: { ...DEFAULT_EFFECTS },
    geometry: {
      crop: { x: 0, y: 0, w: 1, h: 1 },
      aspectRatio: "original",
      straightenDeg: 0,
      perspectiveV: 0,
      perspectiveH: 0,
      flipH: false,
      flipV: false,
    },
    masks: [],
    spots: [],
  };
}

export const DEFAULT_RECIPE: DevelopRecipe = cloneDefaultRecipe();

/** 确保任意外部/旧版或部分配方补全所有新增专业字段 */
export function normalizeRecipe(partial?: Partial<DevelopRecipe> | null): DevelopRecipe {
  const base = cloneDefaultRecipe();
  if (!partial) return base;
  return {
    ...base,
    ...partial,
    toneCurve: partial.toneCurve
      ? {
          rgb: partial.toneCurve.rgb?.length ? partial.toneCurve.rgb : base.toneCurve.rgb,
          red: partial.toneCurve.red?.length ? partial.toneCurve.red : base.toneCurve.red,
          green: partial.toneCurve.green?.length ? partial.toneCurve.green : base.toneCurve.green,
          blue: partial.toneCurve.blue?.length ? partial.toneCurve.blue : base.toneCurve.blue,
        }
      : base.toneCurve,
    hsl: partial.hsl
      ? {
          red: { ...base.hsl.red, ...partial.hsl.red },
          orange: { ...base.hsl.orange, ...partial.hsl.orange },
          yellow: { ...base.hsl.yellow, ...partial.hsl.yellow },
          green: { ...base.hsl.green, ...partial.hsl.green },
          aqua: { ...base.hsl.aqua, ...partial.hsl.aqua },
          blue: { ...base.hsl.blue, ...partial.hsl.blue },
          purple: { ...base.hsl.purple, ...partial.hsl.purple },
          magenta: { ...base.hsl.magenta, ...partial.hsl.magenta },
        }
      : base.hsl,
    colorGrading: partial.colorGrading
      ? {
          shadows: { ...base.colorGrading.shadows, ...partial.colorGrading.shadows },
          midtones: { ...base.colorGrading.midtones, ...partial.colorGrading.midtones },
          highlights: { ...base.colorGrading.highlights, ...partial.colorGrading.highlights },
          global: { ...base.colorGrading.global, ...partial.colorGrading.global },
          balance: partial.colorGrading.balance ?? base.colorGrading.balance,
          blending: partial.colorGrading.blending ?? base.colorGrading.blending,
        }
      : base.colorGrading,
    detail: partial.detail ? { ...base.detail, ...partial.detail } : base.detail,
    effects: partial.effects ? { ...base.effects, ...partial.effects } : base.effects,
    geometry: partial.geometry
      ? {
          ...base.geometry,
          ...partial.geometry,
          crop: partial.geometry.crop
            ? { ...base.geometry.crop, ...partial.geometry.crop }
            : base.geometry.crop,
        }
      : base.geometry,
    masks: Array.isArray(partial.masks) ? partial.masks : base.masks,
    spots: Array.isArray(partial.spots) ? partial.spots : base.spots,
  };
}

export type DarkroomToolMode = "develop" | "mask" | "crop" | "spot" | "pin";

export type WorkspaceMode = "instant" | "pro" | "hyperlab";

export type SoftProofSpace = "off" | "srgb" | "display-p3" | "adobe-rgb" | "fine-art-paper";

// ── 画布「所指即所得」AI 空间落针 ──
export interface CanvasAiPin {
  id: string;
  index: number; // 1, 2, 3...
  x: number; // 归一化图像坐标 0..1
  y: number; // 归一化图像坐标 0..1
  radius: number; // 归一化短边比例 0.03..0.35
  note: string;
  enabled: boolean;
}

// ── 光学物理与 3 层银盐化学胶片实验室配置 ──
export type FilmStockPresetId =
  | "custom"
  | "portra-400"
  | "velvia-50"
  | "cinestill-800t"
  | "ilford-hp5"
  | "alba-dawn-200";

export type BokehApertureShape = "circle" | "polygon" | "swirl" | "bubble";

export interface FilmChannelHdCurve {
  toe: number; // 0..100
  contrast: number; // 0.5..2.0
  shoulder: number; // 0..100
}

export interface OpticalLabConfig {
  enabled: boolean;
  filmStock: FilmStockPresetId;
  hdR: FilmChannelHdCurve;
  hdG: FilmChannelHdCurve;
  hdB: FilmChannelHdCurve;
  dirInhibition: number; // 0..100 DIR 层间抑制
  bokehEnabled: boolean;
  bokehShape: BokehApertureShape;
  bokehFStop: number; // 1.2..8.0
  bokehFocusX: number; // 0..1 焦点水平位置
  bokehFocusY: number; // 0..1 焦点垂直位置
  bokehFocusDepth: number; // 0..1 焦平面深度
  bokehFocusBand?: number; // 0.04..0.6 景深清晰带宽度
  anamorphicEnabled: boolean;
  anamorphicTint: "blue" | "amber";
  anamorphicStrength: number; // 0..100
  anamorphicThreshold: number; // 0.3..1.0
}

export const DEFAULT_OPTICAL_LAB: OpticalLabConfig = {
  enabled: false,
  filmStock: "alba-dawn-200",
  hdR: { toe: 22, contrast: 1.05, shoulder: 36 },
  hdG: { toe: 20, contrast: 1.02, shoulder: 34 },
  hdB: { toe: 24, contrast: 0.98, shoulder: 38 },
  dirInhibition: 28,
  bokehEnabled: false,
  bokehShape: "circle",
  bokehFStop: 2.0,
  bokehFocusX: 0.5,
  bokehFocusY: 0.5,
  bokehFocusDepth: 0.45,
  bokehFocusBand: 0.18,
  anamorphicEnabled: false,
  anamorphicTint: "blue",
  anamorphicStrength: 38,
  anamorphicThreshold: 0.72,
};

export function normalizeOpticalLab(partial?: Partial<OpticalLabConfig> | null): OpticalLabConfig {
  if (!partial) {
    return {
      ...DEFAULT_OPTICAL_LAB,
      hdR: { ...DEFAULT_OPTICAL_LAB.hdR },
      hdG: { ...DEFAULT_OPTICAL_LAB.hdG },
      hdB: { ...DEFAULT_OPTICAL_LAB.hdB },
    };
  }
  return {
    ...DEFAULT_OPTICAL_LAB,
    ...partial,
    hdR: { ...DEFAULT_OPTICAL_LAB.hdR, ...(partial.hdR ?? {}) },
    hdG: { ...DEFAULT_OPTICAL_LAB.hdG, ...(partial.hdG ?? {}) },
    hdB: { ...DEFAULT_OPTICAL_LAB.hdB, ...(partial.hdB ?? {}) },
    bokehFocusX: typeof partial.bokehFocusX === "number" ? partial.bokehFocusX : 0.5,
    bokehFocusY: typeof partial.bokehFocusY === "number" ? partial.bokehFocusY : 0.5,
    bokehFocusDepth:
      typeof partial.bokehFocusDepth === "number"
        ? partial.bokehFocusDepth
        : DEFAULT_OPTICAL_LAB.bokehFocusDepth,
    bokehFocusBand:
      typeof partial.bokehFocusBand === "number"
        ? partial.bokehFocusBand
        : DEFAULT_OPTICAL_LAB.bokehFocusBand,
  };
}

/** 唯一共享判据：只要胶片乳剂 / 物理散景 / 变形拉丝炫光任一层开启即视为光学实验室激活 */
export function hasActiveOpticalLab(cfg?: Partial<OpticalLabConfig> | null): boolean {
  if (!cfg) return false;
  const raw = cfg as Partial<OpticalLabConfig> & {
    filmEnabled?: boolean;
    flareEnabled?: boolean;
  };
  return Boolean(
    raw.enabled ||
      raw.filmEnabled ||
      raw.bokehEnabled ||
      raw.anamorphicEnabled ||
      raw.flareEnabled,
  );
}

// ── 超人类 AiProgram（与 Rust `alba-ai-ops` 1:1 序列化对齐） ──
export type VirtualLightSpec =
  | { DirectionalSun: { direction: [number, number, number]; color: [number, number, number] } }
  | { PointLight: { position: [number, number, number]; radius: number; color: [number, number, number] } }
  | { VolumetricSunbeam: { origin: [number, number]; decay: number; steps: number; color: [number, number, number] } }
  | { RimLight: { direction: [number, number, number]; color: [number, number, number] } };

export interface AiProgramSpec {
  rig?: {
    lights: VirtualLightSpec[];
    relief: number;
  };
  optics?: {
    fog?: { air: [number, number, number]; density: number; vertical: number };
    halation?: { threshold: number; radii_px: [number, number]; amount: number };
    bloom?: { threshold: number; sigma_px: number; amount: number };
  };
  sculpt?: {
    gains: [number, number, number, number, number];
    tones: [number, number, number];
    edge_sigma: number;
  };
  pixels?: {
    delta: [unknown, unknown, unknown];
    space: "Rgb" | "OkLab";
    opacity: number;
  };
  /** 保留 Rust `alba-ai-ops` 其余 5 类扩展字段（如 color_manifold / optimal_transport / semantic_field 等） */
  color_manifold?: unknown;
  optimal_transport?: unknown;
  semantic_field?: unknown;
  [extraKey: string]: unknown;
}

export interface AlbaFlowPackage {
  schema: "alba-flow/v2" | "alba-flow/v1";
  exportedAt: string;
  persona: string;
  explorationRate?: number;
  recipe: DevelopRecipe;
  opticalLab?: OpticalLabConfig;
  aiProgram?: AiProgramSpec;
}

export type ExportFormat =
  | "jpeg"
  | "tiff16"
  | "png16"
  | "webp"
  | "psd16"
  | "avif"
  | "avif10"
  | "avif-pq"
  | "avif-hlg"
  | "exr"
  | "exr32"
  | "ultrahdr";

export type ExportColorSpace = "srgb" | "display-p3" | "adobe-rgb" | "prophoto";

export type ExportSharpenPreset = "none" | "screen-low" | "screen-std" | "glossy-high" | "fine-art";

export interface ExportOptions {
  format: ExportFormat;
  colorSpace: ExportColorSpace;
  quality: number; // 60..100
  maxLongEdge: number; // 0 = 原分辨率
  sharpen: ExportSharpenPreset;
  outputDir: string;
  filenameSuffix: string;
}

export interface RecipeBranch {
  id: string;
  parentId: string | null;
  label: string;
  author: "human" | "ai_system2" | "preset" | "mobile";
  modelName?: string;
  createdAt: string;
  recipe: DevelopRecipe;
  opticalLab?: OpticalLabConfig;
  aiProgram?: AiProgramSpec;
  baselineOpticalLab?: OpticalLabConfig;
  baselineAiProgram?: AiProgramSpec;
  storyboardBaseline?: DevelopRecipe;
  storyboardSteps?: AiWhiteboxStep[];
  storyboardIndex?: number;
  /** 该分支最后一次从磁盘读取或保存成功时确认的修订号，默认 0 */
  diskBranchRevision?: number;
}

export type PhotoFlag = "none" | "pick" | "reject";

export interface PhotoAsset {
  id: string;
  filename: string;
  format: "NEF" | "DNG" | "JPG";
  camera: string;
  lens: string;
  megapixels: string;
  exifSummary: string;
  sceneKind: "alpine-sunrise" | "alpine-forest" | "dji-ridge" | "blue-hour-city";
  customImageUrl?: string;
  filePath?: string;
  /** 标记为内置演示样片（默认星标/旗标不计入个人真实品味样本） */
  isDemoSample?: boolean;
  /** AI 初筛评分（0..1，与用户/相机星级彻底解耦） */
  cullScore?: number | null;
  rating: number; // 0..5
  flag: PhotoFlag;
  albumId: string;
  trashedAt: string | null;
  activeBranchId: string;
  branches: RecipeBranch[];
}

export interface AlbumItem {
  id: string;
  name: string;
  trashedAt: string | null;
  isDemo?: boolean;
}

export interface PresetGene {
  id: string;
  name: string;
  sourceKind: "xmp" | "cube" | "custom";
  /** -1 (冷青) .. +1 (暖金) */
  warmth: number;
  /** -1 (柔和低反差) .. +1 (硬朗高反差) */
  contrastAxis: number;
  category: string;
  delta: Partial<DevelopRecipe>;
  indexedOnly?: boolean;
  missingLut?: boolean;
  trashedAt: string | null;
}

export type ViewMode = "gallery" | "darkroom" | "split2" | "split4" | "genemap";
export type ThemeMode = "night" | "day";

export interface ViewportTransform {
  zoom: number;
  panX: number;
  panY: number;
}

export interface LoupeState {
  active: boolean;
  uvX: number;
  uvY: number;
  radiusPx: number;
}

export interface HistogramStats {
  binsR: number[];
  binsG: number[];
  binsB: number[];
  clipHighR: number;
  clipHighG: number;
  clipHighB: number;
  clipLowPct: number;
}

export interface CanvasTelemetry {
  backend: "webgpu" | "webgl2" | "canvas2d" | "initializing";
  fallbackReason: string | null;
  adapterName: string;
  shaderF16: boolean;
  shaderArithmeticPrecision?: "f32" | "f16";
  maxBufferSizeMB: number;
  uniformBytes: number;
  fps: number | null;
  fpsSampleCount: number;
  frameP50Ms: number;
  frameP95Ms: number;
  submitP50Ms: number;
  submitP95Ms: number;
  presentIntervalMs: number | null;
  presentP95Ms?: number | null;
  frameCount: number;
  imageWidth: number;
  imageHeight: number;
}

// ── 云端大模型暗房协作者（一等公民） ──

export type LlmSourceType =
  | "local_gateway"
  | "local_executor"
  | "cloud_api"
  | "role_slot";

export type LlmRoleSlotId =
  | "darkroom_lead"
  | "fast_copilot"
  | "batch_culler"
  | "aesthetic_reviewer";

export interface LlmRoleSlotBinding {
  slotId: LlmRoleSlotId;
  title: string;
  source: Exclude<LlmSourceType, "role_slot">;
  provider: string;
  model: string;
  thinking: "low" | "medium" | "high" | "xhigh";
  imageTier: "light-grid-145kb" | "hd-2k" | "native-100pct-webp";
}

export interface LlmCollaboratorConfig {
  activeSourceTab: LlmSourceType;
  workMode: "live_coedit" | "headless_batch";
  gatewayUrl: string;
  gatewayModels: string[];
  selectedGatewayModel: string;
  executorKind: "claude" | "codex" | "antigravity" | "pi";
  executorModel: string;
  /** 独立存储的 Codex 生图模型，与普通对话 executorModel 彻底隔离 */
  codexImageModel: string;
  executorReuseSubscription: boolean;
  cloudProvider: "anthropic" | "openai" | "gemini" | "deepseek" | "openrouter" | "custom";
  cloudEndpoint: string;
  cloudModel: string;
  cloudVisionEnabled: boolean;
  roleSlots: LlmRoleSlotBinding[];
  activeSlotId: LlmRoleSlotId;
}

export interface AiWhiteboxStep {
  id: string;
  label: string;
  reason: string;
  enabled: boolean;
  strength: number; // 0..200
  author?: "human" | "ai" | "mobile" | "preset";
  modelName?: string;
  toolName?: string;
  timestamp?: string;
  delta: Partial<DevelopRecipe>;
  /** 步骤应用前的完整基准快照（供 0–200% 全维度无损插值与回放） */
  baseSnapshot?: DevelopRecipe;
  /** 步骤应用后的完整配方快照（100% 强度） */
  snapshot?: DevelopRecipe;
  opticalLabSnapshot?: OpticalLabConfig;
  aiProgramSnapshot?: AiProgramSpec;
}

export interface AiChatGeneratedImage {
  generatedPath: string;
  finalPath: string;
  fusedWithOriginal: boolean;
  generatedWidth: number;
  generatedHeight: number;
  finalWidth: number;
  finalHeight: number;
  previewDataUrl: string;
  rawGeneratedPreviewDataUrl?: string;
  modelUsed: string;
  elapsedMs: number;
}

export interface AiChatEntry {
  id: string;
  role: "user" | "assistant";
  modelLabel?: string;
  timestamp: string;
  content: string;
  appliedSteps?: number;
  generatedImage?: AiChatGeneratedImage;
}

export interface BatchQueueJob {
  id: string;
  batchName: string;
  totalPhotos: number;
  completedPhotos: number;
  failedPhotos?: number;
  status: "running" | "queued" | "paused" | "cancelling" | "done" | "failed" | "cancelled" | "partial_failed";
  modelLabel: string;
  concurrency: number;
  checkpointId: string;
  goalSummary: string;
  lastError?: string | null;
}

export interface TasteSandboxConfig {
  sandboxEnabled: boolean; // 一键品味沙盒（屏蔽历史偏见独立探索）
  personalTasteWeight: number; // 0..100
  referenceInspirationWeight: number; // 0..100
  autoRecordDeltaTheta: boolean;
}
