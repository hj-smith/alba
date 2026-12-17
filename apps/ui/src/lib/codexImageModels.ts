import type { ExecutorModelDto } from "./tauriBridge";

export const DEFAULT_CODEX_IMAGE_MODEL = "gpt-6.3-astra";

const NON_IMAGE_MODEL_PATTERN =
  /(^|[-_/])(stt|speech|tts|whisper|audio)($|[-_/])|local-speech/i;

export function normalizeCodexModelId(id: string): string {
  return id.trim().toLowerCase().replace(/^codex\//, "");
}

/** 仅当模型元数据明确声明支持生图时返回 true */
export function isCodexImageGenModel(
  model: Pick<ExecutorModelDto, "id" | "supports_image_generation">,
): boolean {
  return model.supports_image_generation === true;
}

/** 严格过滤出支持生图的 Codex 模型列表 */
export function filterCodexImageModels(models: ExecutorModelDto[]): ExecutorModelDto[] {
  return models.filter((model) => isCodexImageGenModel(model));
}

function isLikelyGptImageModelName(modelId: string | undefined): boolean {
  const raw = modelId?.trim();
  if (!raw) return false;
  const normalized = normalizeCodexModelId(raw);
  if (!normalized || NON_IMAGE_MODEL_PATTERN.test(normalized)) {
    return false;
  }
  return normalized.startsWith("gpt-");
}

/**
 * 解析当前可用的 Codex 生图模型：
 * - 目录尚未加载完成（catalogLoaded === false）时一律返回 null，禁止在未核实目录前提前放行提交；
 * - 若支持生图的模型列表非空：优先匹配 preferred（忽略大小写与 codex/ 前缀），否则取 is_default 或首项；
 * - 若目录已加载但无任何支持生图的模型：返回 null，绝不静默回退到非生图模型。
 */
export function resolveCodexImageModel(
  preferred: string | undefined,
  imageModels: ExecutorModelDto[],
  catalogLoaded = true,
): string | null {
  if (!catalogLoaded) {
    return null;
  }
  const supported = filterCodexImageModels(imageModels);
  if (supported.length > 0) {
    const prefNorm = preferred?.trim() ? normalizeCodexModelId(preferred) : "";
    if (prefNorm) {
      const matched = supported.find((m) => normalizeCodexModelId(m.id) === prefNorm);
      if (matched) return matched.id;
    }
    const fallback = supported.find((m) => m.is_default) ?? supported[0];
    return fallback.id;
  }
  return null;
}

export function isAllowedCodexImageModelName(modelId: string | undefined): boolean {
  return isLikelyGptImageModelName(modelId);
}
