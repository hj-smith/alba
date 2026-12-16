//! Alba（晨曦）Tauri v2 前后端统一命令桥。
//!
//! 所有参数编辑与画布渲染走 112 字节 Uniform 零拷贝 WebGPU 管线；
//! 仅目录扫描、RAW 解码代理、SQLite 图库、预设导入、导出与全源大模型调度通过本桥与 Rust `alba-app` 通信。

import type {
  DevelopRecipe,
  LlmCollaboratorConfig,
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

export interface AiEditResultDto {
  model_used: string;
  reply: string;
  updated_recipe: DevelopRecipe | null;
  steps_applied: number;
  elapsed_ms: number;
}

export interface BatchJobDto {
  id: string;
  batch_name: string;
  total_photos: number;
  completed_photos: number;
  failed_photos: number;
  status: "running" | "queued" | "paused" | "done";
  model_label: string;
  concurrency: number;
  checkpoint_id: string;
  goal_summary: string;
}

export interface PresetGeneDto {
  id: string;
  name: string;
  source_kind: "xmp" | "cube" | "custom";
  warmth: number;
  contrast_axis: number;
  category: string;
  delta: Partial<DevelopRecipe>;
}

export interface ExportResultDto {
  exported: number;
  failed: number;
  output_dir: string;
  elapsed_ms: number;
}

export const albaBridge = {
  isDesktop: isTauriRuntime,

  scanFolder(folder: string, recursive = false): Promise<ScannedAssetDto[]> {
    return tauriInvoke("scan_raw_folder", { folder, recursive });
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

  saveSidecarRecipe(filePath: string, assetId: string, label: string, recipe: DevelopRecipe): Promise<{ sidecar_path: string }> {
    return tauriInvoke("save_sidecar_recipe", {
      filePath,
      assetId,
      label,
      recipe,
    });
  },

  exportPhoto(
    filePath: string,
    outputPath: string,
    recipe: DevelopRecipe,
    format: "jpeg" | "tiff16" | "png" | "webp",
    quality = 92,
  ): Promise<ExportResultDto> {
    return tauriInvoke("export_single_photo", {
      filePath,
      outputPath,
      recipe,
      format,
      quality,
    });
  },

  importPresetsFolder(folder: string): Promise<{ imported: number; presets: PresetGeneDto[] }> {
    return tauriInvoke("import_presets_folder", { folder });
  },

  probeGatewayModels(gatewayUrl: string): Promise<GatewayProbeDto> {
    return tauriInvoke("probe_llm_gateway", { gatewayUrl });
  },

  detectLocalExecutors(): Promise<ExecutorProbeDto[]> {
    return tauriInvoke("detect_local_executors");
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
};
