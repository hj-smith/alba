export type ToneMapperMode = "agx" | "sigmoid" | "filmic" | "neutral";

export type LutPresetId =
  | "none"
  | "kodak-2383"
  | "classic-chrome"
  | "alpine-dawn"
  | "velvia-deep"
  | "leica-mono";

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
}

export const DEFAULT_RECIPE: DevelopRecipe = {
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
};

export interface RecipeBranch {
  id: string;
  parentId: string | null;
  label: string;
  author: "human" | "ai_system2" | "preset";
  modelName?: string;
  createdAt: string;
  recipe: DevelopRecipe;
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
  maxBufferSizeMB: number;
  uniformBytes: number;
  fps: number;
  frameP50Ms: number;
  frameP95Ms: number;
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
  strength: number; // 0..100
  delta: Partial<DevelopRecipe>;
}

export interface AiChatEntry {
  id: string;
  role: "user" | "assistant";
  modelLabel?: string;
  timestamp: string;
  content: string;
  appliedSteps?: number;
}

export interface BatchQueueJob {
  id: string;
  batchName: string;
  totalPhotos: number;
  completedPhotos: number;
  status: "running" | "queued" | "paused" | "done";
  modelLabel: string;
  concurrency: number;
  checkpointId: string;
  goalSummary: string;
}

export interface TasteSandboxConfig {
  sandboxEnabled: boolean; // 一键品味沙盒（屏蔽历史偏见独立探索）
  personalTasteWeight: number; // 0..100
  referenceInspirationWeight: number; // 0..100
  autoRecordDeltaTheta: boolean;
}
