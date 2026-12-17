//! Alba（晨曦）Tauri v2 前后端统一命令桥。
//!
//! 所有参数编辑与画布渲染走 448B Uniform + 1152B Storage 零拷贝 WebGPU 管线；
//! 目录扫描、RAW 解码代理、SQLite 图库、预设导入、计算摄影、4 阶超融合、AI 程序化、MasterLab、导出与全源大模型调度通过本桥与 Rust `alba-app` 通信。

import type {
  AiProgramSpec,
  AiWhiteboxStep,
  DevelopRecipe,
  ExportColorSpace,
  ExportFormat,
  ExportSharpenPreset,
  LlmCollaboratorConfig,
  OpticalLabConfig,
  PhotoFlag,
  SoftProofSpace,
} from "../types/alba";

export function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

export async function tauriInvoke<T>(
  cmd: string,
  args?: Record<string, unknown>,
): Promise<T> {
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke<T>(cmd, args);
}

/** 安全调用可能尚未在当前桌面构建中注册的新命令（若命令未注册则抛出可识别标记供 UI 优雅回退） */
async function safeOptionalInvoke<T>(
  cmd: string,
  args?: Record<string, unknown>,
): Promise<{ ok: true; data: T } | { ok: false; unsupported: boolean; error: string }> {
  if (!isTauriRuntime()) {
    return { ok: false, unsupported: true, error: "当前为浏览器预览模式" };
  }
  try {
    const data = await tauriInvoke<T>(cmd, args);
    return { ok: true, data };
  } catch (err) {
    const msg = String(err);
    const unsupported =
      msg.toLowerCase().includes("not found") ||
      msg.toLowerCase().includes("unknown command") ||
      msg.includes("未注册");
    return { ok: false, unsupported, error: msg };
  }
}

export interface SavedBranchDto {
  id: string;
  parent_id?: string | null;
  label: string;
  author?: "human" | "ai_system2" | "preset" | "mobile";
  model_name?: string | null;
  created_at?: string;
  recipe: Partial<DevelopRecipe>;
  optical_lab?: Partial<OpticalLabConfig> | null;
  ai_program?: AiProgramSpec | null;
  baseline_optical_lab?: Partial<OpticalLabConfig> | null;
  baseline_ai_program?: AiProgramSpec | null;
  storyboard_steps?: AiWhiteboxStep[] | null;
  storyboard_index?: number | null;
  branch_revision?: number;
}

export interface ScannedAssetDto {
  asset_id: string;
  file_path: string;
  filename: string;
  format: string;
  camera: string;
  lens: string;
  width: number;
  height: number;
  iso: number | null;
  exposure_time_s: number | null;
  f_number: number | null;
  focal_length_mm: number | null;
  preview_data_url: string | null;
  cull_score: number | null;
  cull_pick: string;
  /** 若磁盘侧车 `.alba.json` 存在已保存分支，扫描时直接带回恢复完整分支树 */
  saved_branches?: SavedBranchDto[] | null;
  saved_active_branch_id?: string | null;
  saved_rating?: number | null;
  saved_flag?: PhotoFlag | null;
  load_errors?: string[] | null;
  sidecar_errors?: string[] | null;
  load_error?: string | null;
  sidecar_error?: string | null;
}

export interface AssetPreviewDto {
  data_url: string;
  width: number;
  height: number;
}

export interface DarkroomBaseDto {
  data_url: string;
  width: number;
  height: number;
  dcp_profile?: string | null;
  elapsed_ms: number;
  linearProxyUrl?: string | null;
  linear_proxy_url?: string | null;
  linearRgba16fB64?: string | null;
  linear_rgba16f_b64?: string | null;
  isLinearRec2020?: boolean;
  is_linear_rec2020?: boolean;
}

export interface RecentFoldersDto {
  folders: string[];
}

export interface SaveSidecarDto {
  sidecar_path: string;
  recipe_id?: string;
  stale_ignored?: boolean;
  branch_revision?: number;
}

export interface GatewayProbeDto {
  url: string;
  online: boolean;
  models: string[];
  error: string | null;
}

export interface ExecutorProbeDto {
  kind: string;
  available: boolean;
  binary_path: string | null;
  version: string | null;
}

export interface ExecutorModelDto {
  id: string;
  display_name: string;
  supports_image_generation: boolean;
  is_default: boolean;
}

export interface CodexImageGenRequestDto {
  filePath?: string;
  recipe?: DevelopRecipe;
  prompt: string;
  model?: string;
  thinking?: string;
  aspectRatio?: string;
  pinNotes?: string[];
  superFuseWithOriginal: boolean;
  fusionDetailStrength?: number;
  outputDir?: string;
}

export interface CodexImageGenResultDto {
  generated_path: string;
  final_path: string;
  fused_with_original: boolean;
  generated_width: number;
  generated_height: number;
  final_width: number;
  final_height: number;
  preview_data_url: string;
  raw_generated_preview_data_url?: string;
  model_used: string;
  assistant_note: string;
  elapsed_ms: number;
}

export interface AiExecutedStepDto {
  id: string;
  label: string;
  rationale: string;
  tool_name?: string;
  author?: "ai" | "human" | "mobile";
  recipe_snapshot?: Partial<DevelopRecipe> | null;
  delta?: Partial<DevelopRecipe> | null;
}

export interface AiEditResultDto {
  model_used: string;
  reply: string;
  updated_recipe: DevelopRecipe | null;
  steps_applied: number;
  elapsed_ms: number;
  steps?: AiExecutedStepDto[];
}

export interface BatchJobDto {
  id: string;
  batch_name: string;
  total_photos: number;
  completed_photos: number;
  failed_photos: number;
  status: "running" | "queued" | "paused" | "cancelling" | "done" | "failed" | "cancelled" | "partial_failed";
  model_label: string;
  concurrency: number;
  checkpoint_id: string;
  goal_summary: string;
  last_error?: string | null;
  run_generation?: number;
}

export interface PresetGeneDto {
  id: string;
  name: string;
  source_kind: "xmp" | "cube" | "custom";
  warmth: number;
  contrast_axis: number;
  category: string;
  delta: Partial<DevelopRecipe>;
  indexed_only?: boolean;
  missing_lut?: boolean;
  lut_missing?: boolean;
  lut_resource_status?: string | null;
}

export interface ExportResultDto {
  exported: number;
  failed: number;
  output_dir: string;
  written_path?: string;
  width?: number;
  height?: number;
  color_space?: string;
  bit_depth?: number;
  elapsed_ms: number;
  gallery_published?: boolean;
  gallery_warning?: string | null;
}

export interface ComputationalMergeResultDto {
  output_path: string;
  preview_data_url: string | null;
  frame_previews_data_urls?: string[];
  ghost_preview_data_url?: string | null;
  aligned_ev?: number[];
  width: number;
  height: number;
  elapsed_ms: number;
  summary: string;
}

export interface FreeformLayerRequestDto {
  path: string;
  name: string;
  center: [number, number];
  scale: [number, number];
  rotation_deg: number;
  opacity: number;
  edge_feather_px: number;
  blend_mode: "normal" | "screen" | "multiply" | "soft_light" | "linear_dodge";
  mask_kind: "full" | "linear" | "radial" | "luma";
  mask_start: [number, number];
  mask_end: [number, number];
  mask_center: [number, number];
  mask_radii: [number, number];
  mask_feather: number;
  luma_low: number;
  luma_high: number;
  mask_invert: boolean;
  auto_harmonize_oklab: number;
  pyramid_blend_levels: number;
}

export interface HyperComposeRequestDto {
  operation: string;
  filePaths: string[];
  outputDir?: string;
  mode?: string;
  rows?: number;
  cols?: number;
  gapPx?: number;
  paddingPx?: number;
  cornerRadiusPx?: number;
  fitMode?: string;
  background?: string;
  title?: string;
  subtitle?: string;
  showExifBar?: boolean;
  watermark?: string;
  watermarkOpacity?: number;
  harmonize?: number;
  strength?: number;
  silhouettePolarity?: string;
  silhouetteThreshold?: number;
  backgroundLeak?: number;
  layers?: FreeformLayerRequestDto[];
  direction?: string;
  alignFrames?: boolean;
  trailDecay?: number;
  sliceFeather?: number;
  strobeThreshold?: number;
  alignMaxShiftPx?: number;
  structureGate?: number;
  colorHarmony?: number;
  textureScaleSigma?: number;
  monochromeTexture?: boolean;
  flareStrength?: number;
  flareThreshold?: number;
  weights?: number[];
  autoGrid?: [number, number];
  targetWidth?: number;
  targetHeight?: number;
  numFrames?: number;
  parallaxPath?: string;
  maxDisparityPx?: number;
  focusPlaneDepth?: number;
  maxEdge?: number;
}

export interface AiProgramPreviewDto {
  preview_data_url: string;
  width: number;
  height: number;
  elapsed_ms: number;
  sidecar_saved: boolean;
  summary: string;
}

export interface HeteroItemSummaryDto {
  raw_path: string;
  output_path: string | null;
  intent: string;
  elapsed_ms: number;
  error: string | null;
}

export interface HeteroBatchSummaryDto {
  total: number;
  discovered_count?: number;
  succeeded: number;
  failed: number;
  style_spread_rms: number;
  total_ms: number;
  items: HeteroItemSummaryDto[];
}

export interface PairedDeviceDto {
  id: string;
  name: string;
  platform: string;
  paired_at: string;
  last_used_at: string | null;
  revoked_at: string | null;
  scopes?: string[];
}

export interface SyncStatusDto {
  running: boolean;
  bind_addr: string;
  share_url: string;
  pairing_enabled: boolean;
  active_code: string | null;
  code_expires_at: string | null;
  devices: PairedDeviceDto[];
  inspiration_count: number;
  last_error?: string | null;
}

export interface SyncInspirationDto {
  id: string;
  filename: string;
  note: string;
  tags: string[];
  sentiment: string;
  palette_hex: string[];
  summary: string;
  memory_rules: string[];
  created_at: string;
}

export interface PendingInspirationDto {
  id: string;
  filename?: string;
  note?: string;
  summary?: string;
  palette_hex?: string[];
  recipe?: Partial<DevelopRecipe> | null;
  reversed_recipe?: Partial<DevelopRecipe> | null;
  llm_analysis_deferred?: boolean;
  target_asset_id?: string | null;
  created_at?: string;
}

export interface PendingReviewDto {
  id: string;
  asset_id: string;
  file_path?: string | null;
  filename?: string | null;
  rating?: number | null;
  flag?: PhotoFlag | null;
  revision?: number;
  raw_available?: boolean;
  created_at?: string;
}

// ── MasterLab 强类型返回契约 ──
export interface MasterLabReverseGradeDto {
  recipe: Partial<DevelopRecipe>;
  palette_hex?: string[];
  summary: string;
  confidence?: number | null;
  paired?: boolean;
  delta_e_ok?: number | null;
  baseline_delta_e?: number | null;
  tone_curve?: Partial<DevelopRecipe["toneCurve"]>;
  hsl?: Partial<DevelopRecipe["hsl"]>;
  color_grading?: Partial<DevelopRecipe["colorGrading"]>;
  elapsed_ms?: number;
}

export interface MasterLabOpticalPreviewDto {
  preview_data_url: string;
  width: number;
  height: number;
  elapsed_ms: number;
  sidecar_saved?: boolean;
  focus_band?: number | null;
  optical_lab?: Record<string, unknown> | null;
  summary: string;
}

export interface MasterLabSeriesContinuityDto {
  aligned_count: number;
  delta_ev_rms: number;
  delta_kelvin_rms: number;
  summary: string;
  per_file?: Array<{ file_path: string; exposure_delta_ev: number; temp_delta: number }>;
}

export interface MasterLabCurateStoryDto {
  selected_paths: string[];
  sequence_summary: string;
  narrative_arc?: string[];
}

export interface MasterLabSoftProofDto {
  target_space: string;
  out_of_gamut_pct: number;
  max_delta_e?: number | null;
  warning_data_url?: string | null;
  preview_data_url?: string | null;
  summary?: string;
}

export interface MasterLabWatchStatusDto {
  running: boolean;
  input_dir: string | null;
  output_dir: string | null;
  processed_count: number;
  succeeded_count?: number;
  failed_count?: number;
  skipped_count?: number;
  pending_count?: number;
  last_file?: string | null;
  last_error?: string | null;
  started_at?: string | null;
}

export interface ThirdPartyNoticesDto {
  notices_markdown: string;
  source?: string;
}

export interface WorkflowRunOutputDto {
  output_path: string;
  width: number;
  height: number;
  elapsed_ms: number;
  sidecar_path?: string | null;
  summary?: string;
}

export const albaBridge = {
  isDesktop: isTauriRuntime,

  pickRawFolder(): Promise<string | null> {
    return tauriInvoke("pick_raw_folder");
  },

  pickRawFiles(): Promise<string[]> {
    return tauriInvoke("pick_raw_files");
  },

  pickMediaFiles(): Promise<string[]> {
    return tauriInvoke("pick_media_files");
  },

  pickReferenceImage(): Promise<string | null> {
    return tauriInvoke("pick_reference_image");
  },

  pickExportFolder(): Promise<string | null> {
    return tauriInvoke("pick_export_folder");
  },

  pickPresetFolder(): Promise<string | null> {
    return tauriInvoke("pick_preset_folder");
  },

  openRawPaths(paths: string[]): Promise<ScannedAssetDto[]> {
    return tauriInvoke("open_raw_paths", { paths });
  },

  revealInExplorer(path: string): Promise<void> {
    return tauriInvoke("reveal_in_explorer", { path });
  },

  scanFolder(folder: string, recursive = false): Promise<ScannedAssetDto[]> {
    return tauriInvoke("scan_raw_folder", { folder, recursive });
  },

  loadAssetPreview(filePath: string, maxEdge = 640) {
    return safeOptionalInvoke<AssetPreviewDto>("load_asset_preview", {
      filePath,
      maxEdge,
    });
  },

  loadDarkroomBase(filePath: string, maxEdge = 2048) {
    return safeOptionalInvoke<DarkroomBaseDto>("load_darkroom_base", {
      filePath,
      maxEdge,
    });
  },

  listRecentFolders() {
    return safeOptionalInvoke<RecentFoldersDto>("list_recent_folders", {});
  },

  developPreview(
    filePath: string,
    recipe: DevelopRecipe,
    maxEdge = 2048,
  ): Promise<{ width: number; height: number; data_url: string; elapsed_ms: number }> {
    return tauriInvoke("develop_raw_preview", {
      filePath,
      recipe,
      maxEdge,
    });
  },

  saveSidecarRecipe(
    filePath: string,
    assetId: string,
    label: string,
    recipe: DevelopRecipe,
    extra?: {
      branchId?: string;
      parentId?: string | null;
      opticalLab?: OpticalLabConfig | null;
      aiProgram?: AiProgramSpec | null;
      baselineOpticalLab?: OpticalLabConfig | null;
      baselineAiProgram?: AiProgramSpec | null;
      storyboardSteps?: AiWhiteboxStep[] | null;
      storyboardIndex?: number;
      clearOpticalLab?: boolean;
      clearAiProgram?: boolean;
      clearStoryboardSteps?: boolean;
      clientSessionId?: string;
      clientWriteSeq?: number;
      expectedBranchRevision?: number;
    },
  ): Promise<SaveSidecarDto> {
    const payload: Record<string, unknown> = {
      filePath,
      assetId,
      branchId: extra?.branchId ?? null,
      parentId: extra?.parentId ?? null,
      label,
      recipe,
      opticalLab: extra?.clearOpticalLab ? null : (extra?.opticalLab ?? null),
      aiProgram: extra?.clearAiProgram ? null : (extra?.aiProgram ?? null),
      storyboardSteps: extra?.clearStoryboardSteps ? [] : (extra?.storyboardSteps ?? null),
    };
    if (extra?.clearOpticalLab) payload.clearOpticalLab = true;
    if (extra?.clearAiProgram) payload.clearAiProgram = true;
    if (extra?.clearStoryboardSteps) payload.clearStoryboardSteps = true;
    if (typeof extra?.storyboardIndex === "number") payload.storyboardIndex = extra.storyboardIndex;
    if (extra?.baselineOpticalLab !== undefined) payload.baselineOpticalLab = extra.baselineOpticalLab;
    if (extra?.baselineAiProgram !== undefined) payload.baselineAiProgram = extra.baselineAiProgram;
    if (extra?.clientSessionId) payload.clientSessionId = extra.clientSessionId;
    if (typeof extra?.clientWriteSeq === "number") payload.clientWriteSeq = extra.clientWriteSeq;
    if (typeof extra?.expectedBranchRevision === "number") {
      payload.expectedBranchRevision = extra.expectedBranchRevision;
    }
    return tauriInvoke("save_sidecar_recipe", payload);
  },

  exportPhoto(
    filePath: string,
    outputPath: string,
    recipe: DevelopRecipe,
    format: ExportFormat,
    quality = 92,
    extra?: {
      colorSpace?: ExportColorSpace;
      maxLongEdge?: number;
      sharpen?: ExportSharpenPreset;
      branchId?: string;
      opticalLab?: OpticalLabConfig;
      aiProgram?: AiProgramSpec;
    },
  ): Promise<ExportResultDto> {
    return tauriInvoke("export_single_photo", {
      filePath,
      outputPath,
      recipe,
      opticalLab: extra?.opticalLab ?? null,
      aiProgram: extra?.aiProgram ?? null,
      format,
      quality,
      colorSpace: extra?.colorSpace ?? "srgb",
      maxLongEdge: extra?.maxLongEdge ?? 0,
      sharpen: extra?.sharpen ?? "none",
    });
  },

  mergeHdr(filePaths: string[], outputDir?: string): Promise<ComputationalMergeResultDto> {
    return tauriInvoke("compute_merge_hdr", { filePaths, outputDir: outputDir ?? null });
  },

  stitchPanorama(filePaths: string[], outputDir?: string): Promise<ComputationalMergeResultDto> {
    return tauriInvoke("compute_stitch_panorama", { filePaths, outputDir: outputDir ?? null });
  },

  stackDenoise(filePaths: string[], outputDir?: string): Promise<ComputationalMergeResultDto> {
    return tauriInvoke("compute_stack_denoise", { filePaths, outputDir: outputDir ?? null });
  },

  hyperCompose(req: HyperComposeRequestDto): Promise<ComputationalMergeResultDto> {
    return tauriInvoke("compute_hypercompose", { req });
  },

  runAiProgramPreview(
    filePath: string,
    recipe: DevelopRecipe,
    aiProgram: AiProgramSpec,
    maxEdge = 1600,
    saveSidecar = false,
  ): Promise<AiProgramPreviewDto> {
    return tauriInvoke("run_ai_program_preview", {
      filePath,
      recipe,
      aiProgram,
      maxEdge,
      saveSidecar,
    });
  },

  runHeteroBatch(args: {
    folder: string;
    outputDir: string;
    diversity: number;
    tasteWarmth: number;
    tasteContrast: number;
    tasteAtmosphere: number;
    maxEdge?: number;
    limit?: number | null;
  }): Promise<HeteroBatchSummaryDto> {
    return tauriInvoke("run_hetero_batch_desktop", {
      folder: args.folder,
      outputDir: args.outputDir,
      diversity: args.diversity,
      tasteWarmth: args.tasteWarmth,
      tasteContrast: args.tasteContrast,
      tasteAtmosphere: args.tasteAtmosphere,
      maxEdge: args.maxEdge ?? 2048,
      limit: args.limit ?? null,
    });
  },

  importPresetsFolder(folder: string): Promise<{
    imported: number;
    indexed_only?: number;
    failed?: number;
    presets: PresetGeneDto[];
  }> {
    return tauriInvoke("import_presets_folder", { folder });
  },

  probeGatewayModels(gatewayUrl: string): Promise<GatewayProbeDto> {
    return tauriInvoke("probe_llm_gateway", { gatewayUrl });
  },

  detectLocalExecutors(): Promise<ExecutorProbeDto[]> {
    return tauriInvoke("detect_local_executors");
  },

  listExecutorModels(executorKind: string): Promise<ExecutorModelDto[]> {
    return tauriInvoke("list_executor_models", { executorKind });
  },

  runCodexImageGenerate(request: CodexImageGenRequestDto): Promise<CodexImageGenResultDto> {
    return tauriInvoke("run_codex_image_generate", { request });
  },

  runAiEdit(
    filePath: string | null,
    prompt: string,
    recipe: DevelopRecipe,
    config: LlmCollaboratorConfig,
  ): Promise<AiEditResultDto> {
    return tauriInvoke("run_ai_darkroom_edit", {
      filePath,
      prompt,
      recipe,
      config,
    });
  },

  enqueueBackgroundBatch(
    folder: string,
    batchName: string,
    goalPrompt: string,
    config: LlmCollaboratorConfig,
    concurrency = 2,
  ): Promise<BatchJobDto> {
    return tauriInvoke("enqueue_ai_batch_job", {
      folder,
      batchName,
      goalPrompt,
      config,
      concurrency,
    });
  },

  listBatchJobs(): Promise<BatchJobDto[]> {
    return tauriInvoke("list_ai_batch_jobs");
  },

  cancelBatchJob(jobId: string): Promise<boolean> {
    return tauriInvoke("cancel_ai_batch_job", { jobId });
  },

  resumeBatchJob(jobId: string) {
    return safeOptionalInvoke<BatchJobDto>("resume_ai_batch_job", { jobId });
  },

  syncGetStatus(): Promise<SyncStatusDto> {
    return tauriInvoke("sync_get_status");
  },

  syncStartServer(bindAddr = "0.0.0.0:8787"): Promise<SyncStatusDto> {
    return tauriInvoke("sync_start_server", { bindAddr });
  },

  syncStopServer(): Promise<SyncStatusDto> {
    return tauriInvoke("sync_stop_server");
  },

  syncCreatePairingCode(scopes?: string[]): Promise<SyncStatusDto> {
    if (Array.isArray(scopes) && scopes.length > 0) {
      return tauriInvoke("sync_create_pairing_code", { scopes });
    }
    return tauriInvoke("sync_create_pairing_code");
  },

  syncSetDeviceScopes(deviceId: string, scopes: string[]) {
    return safeOptionalInvoke<SyncStatusDto>("sync_set_device_scopes", { deviceId, scopes });
  },

  syncRevokeDevice(deviceId: string): Promise<SyncStatusDto> {
    return tauriInvoke("sync_revoke_device", { deviceId });
  },

  syncListInspirations(): Promise<SyncInspirationDto[]> {
    return tauriInvoke("sync_list_inspirations");
  },

  syncListPendingInspirations() {
    return safeOptionalInvoke<PendingInspirationDto[]>("sync_list_pending_inspirations", {});
  },

  syncAckPendingInspiration(id: string) {
    return safeOptionalInvoke<boolean>("sync_ack_pending_inspiration", { id });
  },

  syncListPendingReviews() {
    return safeOptionalInvoke<PendingReviewDto[]>("sync_list_pending_reviews", {});
  },

  async syncAckPendingReview(
    id: string,
    expectedRevision: number,
  ): Promise<{ ok: true; data: boolean } | { ok: false; unsupported: boolean; error: string }> {
    if (!Number.isInteger(expectedRevision) || expectedRevision <= 0) {
      return {
        ok: false,
        unsupported: false,
        error: "缺少有效同步版本号，已取消确认",
      };
    }
    return safeOptionalInvoke<boolean>("sync_ack_pending_review", { id, expectedRevision });
  },

  getThirdPartyNotices() {
    return safeOptionalInvoke<ThirdPartyNoticesDto>("get_third_party_notices", {});
  },

  // ── MasterLab 扩展命令（零虚构严格返回） ──
  masterlabReverseGrade(referencePath: string, sourcePath?: string | null) {
    return safeOptionalInvoke<MasterLabReverseGradeDto>("masterlab_reverse_grade", {
      referencePath,
      sourcePath: sourcePath ?? null,
    });
  },

  masterlabOpticalPreview(
    filePath: string,
    config: OpticalLabConfig,
    options?: {
      recipe?: DevelopRecipe;
      maxEdge?: number;
      saveSidecar?: boolean;
    },
  ) {
    return safeOptionalInvoke<MasterLabOpticalPreviewDto>("masterlab_optical_preview", {
      filePath,
      recipe: options?.recipe ?? null,
      config,
      maxEdge: options?.maxEdge ?? 1600,
      saveSidecar: options?.saveSidecar ?? false,
    });
  },

  masterlabSeriesContinuity(filePaths: string[]) {
    return safeOptionalInvoke<MasterLabSeriesContinuityDto>("masterlab_series_continuity", {
      filePaths,
    });
  },

  masterlabCurateStory(filePaths: string[], targetCount: number) {
    return safeOptionalInvoke<MasterLabCurateStoryDto>("masterlab_curate_story", {
      filePaths,
      targetCount,
    });
  },

  masterlabSoftProof(
    filePath: string,
    targetSpace: SoftProofSpace,
    options?: {
      recipe?: DevelopRecipe;
      maxEdge?: number;
      opticalLab?: OpticalLabConfig;
      aiProgram?: AiProgramSpec;
    },
  ) {
    const payload: Record<string, unknown> = {
      filePath,
      recipe: options?.recipe ?? null,
      targetSpace,
      maxEdge: options?.maxEdge ?? 1280,
    };
    if (options?.opticalLab !== undefined) payload.opticalLab = options.opticalLab;
    if (options?.aiProgram !== undefined) payload.aiProgram = options.aiProgram;
    return safeOptionalInvoke<MasterLabSoftProofDto>("masterlab_soft_proof", payload);
  },

  masterlabWatchStart(inputDir: string, outputDir: string, flowJson?: string) {
    return safeOptionalInvoke<MasterLabWatchStatusDto>("masterlab_watch_start", {
      inputDir,
      outputDir,
      flowJson: flowJson ?? null,
    });
  },

  masterlabWatchStop() {
    return safeOptionalInvoke<MasterLabWatchStatusDto>("masterlab_watch_stop");
  },

  masterlabWatchStatus() {
    return safeOptionalInvoke<MasterLabWatchStatusDto>("masterlab_watch_status");
  },

  runWorkflowDesktop(args: {
    filePath: string;
    outputPath: string;
    workflow: unknown;
    longEdgePx?: number;
    saveSidecar?: boolean;
  }) {
    return safeOptionalInvoke<WorkflowRunOutputDto>("run_workflow_desktop", {
      filePath: args.filePath,
      outputPath: args.outputPath,
      workflow: args.workflow,
      longEdgePx: args.longEdgePx ?? 2048,
      saveSidecar: args.saveSidecar ?? false,
    });
  },
};
