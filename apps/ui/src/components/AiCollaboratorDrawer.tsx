import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Bot,
  Cloud,
  Copy,
  Cpu,
  Crosshair,
  GitBranch,
  ImagePlus,
  Layers,
  Pause,
  Play,
  Plus,
  RefreshCw,
  Send,
  ShieldCheck,
  Sliders,
  Sparkles,
  Terminal,
  Trash2,
  Wand2,
  X,
} from "lucide-react";
import type {
  AiChatEntry,
  AiWhiteboxStep,
  BatchQueueJob,
  CanvasAiPin,
  LlmCollaboratorConfig,
  LlmSourceType,
  RecipeBranch,
  TasteSandboxConfig,
} from "../types/alba";
import { GlassButton } from "@/components/liquid-glass";
import { Switch } from "@/components/liquid-glass/controls/Switch";
import { AlbaGlassTabs } from "./AlbaGlassPrimitives";
import {
  albaBridge,
  type ExecutorModelDto,
  type ExecutorProbeDto,
} from "../lib/tauriBridge";
import {
  filterCodexImageModels,
  resolveCodexImageModel,
} from "../lib/codexImageModels";

type ExecutorKindId = LlmCollaboratorConfig["executorKind"];

const EXECUTOR_META: Array<{
  id: ExecutorKindId;
  label: string;
  defaultModel: string;
  supportsImageGen?: boolean;
}> = [
  { id: "codex", label: "Codex", defaultModel: "gpt-6.3-astra", supportsImageGen: true },
  { id: "claude", label: "Claude", defaultModel: "claude-opus-5-5" },
  { id: "antigravity", label: "Antigravity", defaultModel: "gemini-4-neon" },
  { id: "pi", label: "Pi", defaultModel: "pi-acp-bridge" },
];

function normalizeExecutorKind(raw: string): ExecutorKindId | null {
  const k = raw.trim().toLowerCase().replace(/[-\s]+/g, "_");
  if (k === "codex" || k === "codex_cli") return "codex";
  if (k === "claude" || k === "claude_code" || k === "claude_code_cli") return "claude";
  if (k === "antigravity" || k === "antigravity_cli" || k === "agy") return "antigravity";
  if (k === "pi" || k === "pi_cli") return "pi";
  return null;
}

function getDefaultExecutorModel(kind: ExecutorKindId): string {
  return EXECUTOR_META.find((m) => m.id === kind)?.defaultModel ?? "gpt-6.3-astra";
}

interface AiCollaboratorDrawerProps {
  open: boolean;
  activePhotoName: string;
  activePhotoPath?: string;
  isDemoPhoto?: boolean;
  config: LlmCollaboratorConfig;
  steps: AiWhiteboxStep[];
  storyboardIndex: number; // 0 = 原片, 1..steps.length = 执行至第 N 步
  pins: CanvasAiPin[];
  pinModeActive: boolean;
  selectedPinId: string | null;
  chat: AiChatEntry[];
  branches: RecipeBranch[];
  activeBranchId: string;
  batchJobs: BatchQueueJob[];
  sandbox: TasteSandboxConfig;
  generatingImage?: boolean;
  onClose: () => void;
  onConfigChange: (next: LlmCollaboratorConfig) => void;
  onToggleStep: (stepId: string) => void;
  onStepStrengthChange: (stepId: string, strength: number) => void;
  onStoryboardIndexChange: (stepIdx: number) => void;
  onForkAtStoryboardStep: (stepIdx: number) => void;
  onGenerateDemoStoryboard?: () => void;
  onTogglePinMode: () => void;
  onSelectPin: (pinId: string | null) => void;
  onDeletePin: (pinId: string) => void;
  onClearPins: () => void;
  onSendPrompt: (prompt: string) => void;
  onGenerateCodexImage?: (opts: {
    prompt: string;
    model?: string;
    aspectRatio: string;
    superFuseWithOriginal: boolean;
  }) => Promise<void> | void;
  onAddImageToStudio?: (filePath: string) => void;
  onCopyFilePath?: (filePath: string) => void;
  onSelectBranch: (branchId: string) => void;
  onForkBranch: (label: string) => void;
  onToggleJobStatus: (jobId: string) => void;
  onAddBatchJob: (name: string, goal: string) => void;
  onSandboxChange: (next: TasteSandboxConfig) => void;
}

const SOURCE_TABS: Array<{ id: LlmSourceType; label: string; icon: React.ReactNode }> = [
  { id: "local_gateway", label: "本地服务", icon: <Cpu size={12} /> },
  { id: "local_executor", label: "本机工具", icon: <Terminal size={12} /> },
  { id: "cloud_api", label: "云端服务", icon: <Cloud size={12} /> },
  { id: "role_slot", label: "助手角色", icon: <Sliders size={12} /> },
];

const QUICK_PROMPTS = [
  "晨曦雪山通透：压雪峰高光、提松林暗部",
  "电影胶片感：暖金高光 + 柔和反差",
  "蓝调冷清：色温偏冷、保护暗部不死黑",
  "新建对比版本：高反差黑白银盐",
];

const QUICK_IMAGE_PROMPTS = [
  "把天空换成绚丽落日晚霞，前景保持不变",
  "在山谷间增加柔和晨雾与丁达尔光束",
  "保持主体清晰，将背景虚化为自然散景",
];

/**
 * 一等核心「云端大模型暗房协作者」可折叠抽屉：
 * - 四类来源自由配置（Magpie/llama-swap 本地网关、Claude/Codex/Antigravity/Pi 执行器、官方云端 API、角色插槽热切）
 * - 双工作态切换：前台实时对话看调（60fps 可见白盒步骤） ⇄ 后台静默批量托管队列（断点续跑）
 * - 白盒参数步骤开关/强度、配方分支树与一键品味沙盒
 */
export const AiCollaboratorDrawer: React.FC<AiCollaboratorDrawerProps> = ({
  open,
  activePhotoName,
  activePhotoPath,
  isDemoPhoto = false,
  config,
  steps,
  storyboardIndex,
  pins,
  pinModeActive,
  selectedPinId,
  chat,
  branches,
  activeBranchId,
  batchJobs,
  sandbox,
  generatingImage = false,
  onClose,
  onConfigChange,
  onToggleStep,
  onStepStrengthChange,
  onStoryboardIndexChange,
  onForkAtStoryboardStep,
  onGenerateDemoStoryboard,
  onTogglePinMode,
  onSelectPin,
  onDeletePin,
  onClearPins,
  onSendPrompt,
  onGenerateCodexImage,
  onAddImageToStudio,
  onCopyFilePath,
  onSelectBranch,
  onForkBranch,
  onToggleJobStatus,
  onAddBatchJob,
  onSandboxChange,
}) => {
  const [promptInput, setPromptInput] = useState("");
  const [newJobName, setNewJobName] = useState("");
  const [newJobGoal, setNewJobGoal] = useState("组图曝光白平衡统一 + 柔和护高光 + 生成双版本对比");
  const [probeMsg, setProbeMsg] = useState<string | null>(null);
  const [configCollapsed, setConfigCollapsed] = useState(false);
  const [isPlayingStory, setIsPlayingStory] = useState(false);

  // 本机工具自动探测与模型列表
  const [executorProbes, setExecutorProbes] = useState<Partial<Record<ExecutorKindId, ExecutorProbeDto>>>({});
  const [probingExecutors, setProbingExecutors] = useState(false);
  const [executorProbeError, setExecutorProbeError] = useState<string | null>(null);
  const [executorModelsByKind, setExecutorModelsByKind] = useState<
    Partial<Record<ExecutorKindId, ExecutorModelDto[]>>
  >({});
  const [loadingModelsKind, setLoadingModelsKind] = useState<ExecutorKindId | null>(null);
  const [modelsError, setModelsError] = useState<string | null>(null);
  const probedOnceRef = useRef(false);
  const executorModelsByKindRef = useRef<Partial<Record<ExecutorKindId, ExecutorModelDto[]>>>({});
  executorModelsByKindRef.current = executorModelsByKind;
  const inFlightModelLoadsRef = useRef<Partial<Record<ExecutorKindId, Promise<void>>>>({});
  const configRef = useRef(config);
  configRef.current = config;

  // 对话双模式：智能调色 vs GPT 创意重绘
  const [chatMode, setChatMode] = useState<"color_edit" | "gpt_image">("color_edit");
  const [superFuseWithOriginal, setSuperFuseWithOriginal] = useState(true);
  const [aspectRatio, setAspectRatio] = useState<string>("original");
  const [rawPreviewByMsg, setRawPreviewByMsg] = useState<Record<string, boolean>>({});
  const [imageModelError, setImageModelError] = useState<string | null>(null);

  const applyExecutorSelection = useCallback(
    (kind: ExecutorKindId, model?: string) => {
      const cur = configRef.current;
      const meta = EXECUTOR_META.find((m) => m.id === kind);
      const nextModel =
        model !== undefined
          ? model.trim()
          : (cur.executorModel ?? "").trim() || getDefaultExecutorModel(kind);
      const nextSlots = cur.roleSlots.map((s) =>
        s.slotId === cur.activeSlotId
          ? {
              ...s,
              source: "local_executor" as const,
              provider: `${meta?.label ?? kind} 本机已登录工具`,
              model: nextModel || s.model,
            }
          : s,
      );
      onConfigChange({
        ...cur,
        executorKind: kind,
        executorModel: nextModel,
        roleSlots: nextSlots,
      });
    },
    [onConfigChange],
  );

  const loadModelsForExecutor = useCallback(
    async (kind: ExecutorKindId, syncToConfig = false, force = false) => {
      if (!albaBridge.isDesktop()) return;
      if (!force && executorModelsByKindRef.current[kind] !== undefined) {
        if (syncToConfig) {
          const cached = executorModelsByKindRef.current[kind] ?? [];
          if (cached.length > 0) {
            const curModel = configRef.current.executorModel?.trim();
            const matched = curModel ? cached.find((m) => m.id === curModel) : undefined;
            if (!matched) {
              const preferred = cached.find((m) => m.is_default) ?? cached[0];
              applyExecutorSelection(kind, preferred.id);
            }
          }
        }
        return;
      }
      const existingInFlight = inFlightModelLoadsRef.current[kind];
      if (existingInFlight) {
        await existingInFlight;
        return;
      }
      setLoadingModelsKind(kind);
      setModelsError(null);
      const task = (async () => {
        try {
          const list = await albaBridge.listExecutorModels(kind);
          executorModelsByKindRef.current = { ...executorModelsByKindRef.current, [kind]: list };
          setExecutorModelsByKind((prev) => ({ ...prev, [kind]: list }));
          if (syncToConfig && list.length > 0) {
            const curModel = configRef.current.executorModel?.trim();
            const matched = curModel ? list.find((m) => m.id === curModel) : undefined;
            if (!matched) {
              const preferred = list.find((m) => m.is_default) ?? list[0];
              applyExecutorSelection(kind, preferred.id);
            }
          }
        } catch (err) {
          setModelsError(`读取模型列表失败：${String(err)}`);
        } finally {
          delete inFlightModelLoadsRef.current[kind];
          setLoadingModelsKind((prev) => (prev === kind ? null : prev));
        }
      })();
      inFlightModelLoadsRef.current[kind] = task;
      await task;
    },
    [applyExecutorSelection],
  );

  const refreshExecutors = useCallback(async () => {
    if (!albaBridge.isDesktop()) {
      setExecutorProbeError("当前为网页预览模式，请在桌面端 Alba 中检测本机已安装工具。");
      return;
    }
    setProbingExecutors(true);
    setExecutorProbeError(null);
    try {
      const list = await albaBridge.detectLocalExecutors();
      const map: Partial<Record<ExecutorKindId, ExecutorProbeDto>> = {};
      for (const item of list) {
        const norm = normalizeExecutorKind(item.kind);
        if (norm) map[norm] = item;
      }
      setExecutorProbes(map);
      probedOnceRef.current = true;
    } catch (err) {
      setExecutorProbeError(`检测本机工具失败：${String(err)}`);
    } finally {
      setProbingExecutors(false);
    }
  }, []);

  // 首次打开抽屉、切到「本机工具」或进入「GPT 创意重绘」时自动探测本机工具
  useEffect(() => {
    if (!open) return;
    if (!probedOnceRef.current || config.activeSourceTab === "local_executor") {
      void refreshExecutors();
    }
  }, [open, config.activeSourceTab, refreshExecutors]);

  // 切到「本机工具」或切换工具时按需加载对应模型列表（仅未加载过时请求，合并并发在途请求，杜绝重复拉取）
  useEffect(() => {
    if (!open || !albaBridge.isDesktop()) return;
    if (config.activeSourceTab === "local_executor") {
      void loadModelsForExecutor(config.executorKind, true, false);
      if (config.executorKind !== "codex" && executorModelsByKindRef.current.codex === undefined) {
        void loadModelsForExecutor("codex", false, false);
      }
    }
  }, [open, config.activeSourceTab, config.executorKind, loadModelsForExecutor]);

  // 切到「GPT 创意重绘」时按需加载 Codex 模型列表
  useEffect(() => {
    if (!open || !albaBridge.isDesktop()) return;
    if (chatMode === "gpt_image" && executorModelsByKindRef.current.codex === undefined) {
      void loadModelsForExecutor("codex", false, false);
    }
  }, [open, chatMode, loadModelsForExecutor]);

  const codexProbe = executorProbes.codex;
  const currentExecutorModels = useMemo(
    () => executorModelsByKind[config.executorKind] ?? [],
    [executorModelsByKind, config.executorKind],
  );
  const codexCatalogLoaded = executorModelsByKind.codex !== undefined;
  const codexModels = useMemo(
    () => executorModelsByKind.codex ?? [],
    [executorModelsByKind],
  );
  const codexImageModels = useMemo(
    () => filterCodexImageModels(codexModels),
    [codexModels],
  );
  const currentExecutorModelValue =
    config.executorModel?.trim() || getDefaultExecutorModel(config.executorKind);
  const resolvedCodexImageModel = useMemo(
    () =>
      resolveCodexImageModel(
        config.codexImageModel,
        codexImageModels,
        codexCatalogLoaded,
      ),
    [config.codexImageModel, codexImageModels, codexCatalogLoaded],
  );
  const noCodexImageModelAvailable = codexCatalogLoaded && !resolvedCodexImageModel;
  const codexImageCatalogPending = albaBridge.isDesktop() && !codexCatalogLoaded;
  const enabledPinCount = useMemo(() => pins.filter((p) => p.enabled).length, [pins]);

  // 分镜自动逐帧回放（每 850ms 推进一步，驱动 60fps 主画布实时演进）
  useEffect(() => {
    if (!isPlayingStory) return;
    if (steps.length === 0) {
      setIsPlayingStory(false);
      return;
    }
    const timer = window.setInterval(() => {
      onStoryboardIndexChange(storyboardIndex >= steps.length ? 0 : storyboardIndex + 1);
    }, 850);
    return () => window.clearInterval(timer);
  }, [isPlayingStory, onStoryboardIndexChange, steps.length, storyboardIndex]);

  // 步数变更时若超出范围则停止回放
  useEffect(() => {
    if (storyboardIndex > steps.length) {
      setIsPlayingStory(false);
    }
  }, [steps.length, storyboardIndex]);

  if (!open) return null;

  const activeSlot =
    config.roleSlots.find((s) => s.slotId === config.activeSlotId) ?? config.roleSlots[0];

  const handleSubmitChat = (e: React.FormEvent) => {
    e.preventDefault();
    const text = promptInput.trim();
    if (!text) return;
    if (chatMode === "gpt_image") {
      if (generatingImage) return;
      if (albaBridge.isDesktop() && !codexCatalogLoaded) {
        setImageModelError("正在检测本机 Codex 模型列表，请稍候片刻再试");
        return;
      }
      const targetModel = resolveCodexImageModel(
        config.codexImageModel,
        codexImageModels,
        codexCatalogLoaded,
      );
      if (!targetModel) {
        setImageModelError("当前未检测到支持生图的 Codex GPT 模型，请检查本机 Codex 配置");
        return;
      }
      setImageModelError(null);
      void onGenerateCodexImage?.({
        prompt: text,
        model: targetModel,
        aspectRatio,
        superFuseWithOriginal,
      });
      setPromptInput("");
      return;
    }
    setIsPlayingStory(false);
    onSendPrompt(text);
    setPromptInput("");
  };

  const handleDiscoverGateway = async () => {
    if (albaBridge.isDesktop()) {
      setProbeMsg(`正在连接 ${config.gatewayUrl} …`);
      try {
        const res = await albaBridge.probeGatewayModels(config.gatewayUrl);
        if (res.online && res.models.length > 0) {
          onConfigChange({
            ...config,
            gatewayModels: res.models,
            selectedGatewayModel: res.models.includes(config.selectedGatewayModel)
              ? config.selectedGatewayModel
              : res.models[0],
          });
          setProbeMsg(`已连接 · ${res.url}（获取到 ${res.models.length} 个可用模型）`);
        } else {
          setProbeMsg(`未检测到可用模型：${res.error ?? "返回列表为空"}`);
        }
        return;
      } catch (err) {
        setProbeMsg(`连接失败：${String(err)}`);
        return;
      }
    }
    setProbeMsg(
      `已就绪 ${config.gatewayUrl}（预置 ${config.gatewayModels.length} 个可用模型）`,
    );
  };

  const handleCreateBatch = (e: React.FormEvent) => {
    e.preventDefault();
    const name = newJobName.trim() || "后台批量修图任务";
    onAddBatchJob(name, newJobGoal.trim() || "自动选片与修图");
    setNewJobName("");
  };

  return (
    <aside className="alba-plain-panel flex h-full w-[336px] shrink-0 flex-col overflow-hidden rounded-2xl">
      {/* 头部标题 + 液态玻璃工作态双切换 */}
      <div
        className="border-b px-3 py-2.5"
        style={{ borderColor: "var(--alba-border)" }}
      >
        <div className="mb-2 flex items-center justify-between">
          <div className="flex items-center gap-1.5">
            <Bot size={15} style={{ color: "var(--alba-accent)" }} />
            <span className="text-[12px] font-semibold">AI 修图助手</span>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-full p-1 transition-colors hover:opacity-80"
            style={{ color: "var(--alba-muted)" }}
            title="收起 AI 助手 (A)"
          >
            <X size={14} />
          </button>
        </div>

        {/* 双工作态：单张实时对话 vs 后台批量处理 */}
        <AlbaGlassTabs<"live_coedit" | "headless_batch">
          aria-label="AI 助手工作模式"
          size="sm"
          fullWidth
          value={config.workMode}
          onValueChange={(mode) => onConfigChange({ ...config, workMode: mode })}
          options={[
            { value: "live_coedit", label: "单张实时对话" },
            { value: "headless_batch", label: `后台批量处理 (${batchJobs.length})` },
          ]}
        />
      </div>

      {/* 可滚动主内容区 */}
      <div className="flex-1 space-y-3 overflow-y-auto px-3 py-2.5">
        {/* 1. 四类模型来源配置卡片（可折叠省空间） */}
        <div
          className="rounded-lg border"
          style={{
            background: "var(--alba-surface)",
            borderColor: "var(--alba-border)",
          }}
        >
          <button
            type="button"
            onClick={() => setConfigCollapsed((v) => !v)}
            className="flex w-full items-center justify-between px-2.5 py-2 text-left text-[11px]"
          >
            <div className="flex min-w-0 items-center gap-1.5">
              <Sparkles size={12} style={{ color: "var(--alba-accent)" }} />
              <span className="truncate font-medium">
                当前：{activeSlot.title} · {activeSlot.model}
              </span>
            </div>
            <span className="shrink-0 text-[10px]" style={{ color: "var(--alba-muted)" }}>
              {configCollapsed ? "展开来源 ▾" : "收起 ▴"}
            </span>
          </button>

          {!configCollapsed && (
            <div
              className="space-y-2 border-t px-2.5 py-2"
              style={{ borderColor: "var(--alba-border)" }}
            >
              <AlbaGlassTabs<LlmSourceType>
                aria-label="模型来源"
                size="xs"
                fullWidth
                value={config.activeSourceTab}
                onValueChange={(tabId) =>
                  onConfigChange({ ...config, activeSourceTab: tabId })
                }
                options={SOURCE_TABS.map((tab) => ({
                  value: tab.id,
                  label: tab.label,
                  title: tab.label,
                }))}
              />

              {config.activeSourceTab === "local_gateway" && (
                <div className="space-y-1.5 text-[11px]">
                  <div className="flex items-center gap-1">
                    <input
                      type="text"
                      value={config.gatewayUrl}
                      placeholder="模型服务地址"
                      title="模型服务地址"
                      onChange={(e) =>
                        onConfigChange({ ...config, gatewayUrl: e.target.value })
                      }
                      className="min-w-0 flex-1 rounded border px-2 py-1 font-mono text-[10px] outline-none"
                      style={{
                        background: "var(--alba-panel)",
                        borderColor: "var(--alba-border)",
                        color: "var(--alba-text)",
                      }}
                    />
                    <button
                      type="button"
                      onClick={handleDiscoverGateway}
                      className="shrink-0 rounded border px-2 py-1 text-[10px]"
                      style={{
                        borderColor: "var(--alba-border-strong)",
                        color: "var(--alba-accent)",
                      }}
                    >
                      刷新可用模型
                    </button>
                  </div>
                  <select
                    value={config.selectedGatewayModel}
                    onChange={(e) => {
                      const model = e.target.value;
                      const nextSlots = config.roleSlots.map((s) =>
                        s.slotId === config.activeSlotId
                          ? { ...s, source: "local_gateway" as const, model, provider: "本地模型服务" }
                          : s,
                      );
                      onConfigChange({
                        ...config,
                        selectedGatewayModel: model,
                        roleSlots: nextSlots,
                      });
                    }}
                    className="w-full rounded border px-2 py-1 font-mono text-[10px] outline-none"
                    style={{
                      background: "var(--alba-panel)",
                      borderColor: "var(--alba-border)",
                      color: "var(--alba-text)",
                    }}
                  >
                    {config.gatewayModels.map((m) => (
                      <option key={m} value={m}>
                        {m}
                      </option>
                    ))}
                  </select>
                  {probeMsg && (
                    <div className="text-[10px]" style={{ color: "var(--alba-ok)" }}>
                      {probeMsg}
                    </div>
                  )}
                </div>
              )}

              {config.activeSourceTab === "local_executor" && (
                <div className="space-y-2 text-[11px]" data-testid="local-executor-panel">
                  <div className="flex items-center justify-between text-[10px]">
                    <span className="font-medium" style={{ color: "var(--alba-muted)" }}>
                      本机已安装工具
                    </span>
                    <button
                      type="button"
                      data-testid="refresh-executors-btn"
                      disabled={probingExecutors}
                      onClick={() => {
                        void refreshExecutors();
                        void loadModelsForExecutor(config.executorKind, true, true);
                        if (config.executorKind !== "codex") {
                          void loadModelsForExecutor("codex", false, true);
                        }
                      }}
                      className="flex items-center gap-1 rounded border px-1.5 py-0.5 text-[10px] disabled:opacity-50"
                      style={{
                        borderColor: "var(--alba-border-strong)",
                        color: "var(--alba-accent)",
                      }}
                    >
                      <RefreshCw size={10} className={probingExecutors ? "animate-spin" : ""} />
                      {probingExecutors ? "检测中…" : "重新检测"}
                    </button>
                  </div>
                  <div className="grid grid-cols-2 gap-1.5">
                    {EXECUTOR_META.map((meta) => {
                      const probe = executorProbes[meta.id];
                      const available = Boolean(probe?.available);
                      const selected = config.executorKind === meta.id;
                      const statusText = probingExecutors && !probe
                        ? "检测中…"
                        : available
                          ? probe?.version
                            ? `已就绪 · ${probe.version.trim().slice(0, 18)}`
                            : "已就绪"
                          : "未检测到";
                      return (
                        <button
                          key={meta.id}
                          type="button"
                          data-testid={`executor-card-${meta.id}`}
                          onClick={() => {
                            const cached = executorModelsByKindRef.current[meta.id];
                            const preferred =
                              cached?.find((m) => m.is_default)?.id ??
                              cached?.[0]?.id ??
                              (cached ? "" : configRef.current.executorKind === meta.id ? configRef.current.executorModel : "");
                            applyExecutorSelection(meta.id, preferred || undefined);
                            void loadModelsForExecutor(meta.id, true, false);
                          }}
                          className="flex flex-col gap-0.5 rounded-lg border px-2 py-1.5 text-left transition-colors"
                          style={{
                            background: selected ? "var(--alba-accent-soft)" : "var(--alba-panel)",
                            borderColor: selected ? "var(--alba-accent)" : "var(--alba-border)",
                            color: "var(--alba-text)",
                          }}
                          title={probe?.binary_path ?? `${meta.label} 本机工具`}
                        >
                          <div className="flex items-center justify-between gap-1">
                            <span className="truncate text-[10px] font-semibold">
                              {meta.label}
                            </span>
                            {meta.supportsImageGen && (
                              <span
                                data-testid="codex-image-capability-badge"
                                className="shrink-0 rounded-full px-1.5 py-0 text-[8px] font-semibold"
                                style={{
                                  background:
                                    codexCatalogLoaded && codexImageModels.length === 0
                                      ? "rgba(180, 180, 188, 0.16)"
                                      : "rgba(226, 180, 120, 0.22)",
                                  color:
                                    codexCatalogLoaded && codexImageModels.length === 0
                                      ? "var(--alba-muted)"
                                      : "var(--alba-accent)",
                                }}
                              >
                                {!codexCatalogLoaded
                                  ? "检测生图能力中…"
                                  : codexImageModels.length > 0
                                    ? "支持 GPT 生图"
                                    : "当前无生图模型"}
                              </span>
                            )}
                          </div>
                          <div className="flex items-center gap-1 text-[9px]">
                            <span
                              className="h-1.5 w-1.5 shrink-0 rounded-full"
                              style={{
                                background: available ? "#68c78a" : "var(--alba-subtle)",
                              }}
                            />
                            <span
                              className="truncate"
                              style={{ color: available ? "#68c78a" : "var(--alba-subtle)" }}
                            >
                              {statusText}
                            </span>
                          </div>
                        </button>
                      );
                    })}
                  </div>

                  {executorProbeError && (
                    <div className="text-[10px]" style={{ color: "var(--alba-muted)" }}>
                      {executorProbeError}
                    </div>
                  )}

                  {/* 模型选择（自动列表 + 手动输入） */}
                  <div className="space-y-1">
                    <div className="flex items-center justify-between text-[10px]">
                      <span style={{ color: "var(--alba-muted)" }}>使用模型</span>
                      {loadingModelsKind === config.executorKind && (
                        <span className="text-[9px]" style={{ color: "var(--alba-subtle)" }}>
                          正在加载模型列表…
                        </span>
                      )}
                    </div>
                    <select
                      data-testid="executor-model-select"
                      aria-label="选择本机工具模型"
                      value={currentExecutorModelValue}
                      onChange={(e) => applyExecutorSelection(config.executorKind, e.target.value)}
                      className="w-full rounded border px-2 py-1 font-mono text-[10px] outline-none"
                      style={{
                        background: "var(--alba-panel)",
                        borderColor: "var(--alba-border)",
                        color: "var(--alba-text)",
                      }}
                    >
                      {!currentExecutorModels.some((m) => m.id === currentExecutorModelValue) && (
                        <option value={currentExecutorModelValue}>{currentExecutorModelValue}</option>
                      )}
                      {currentExecutorModels.map((m) => (
                        <option key={m.id} value={m.id}>
                          {m.display_name}
                          {m.supports_image_generation ? "（支持生图）" : ""}
                        </option>
                      ))}
                    </select>
                    <input
                      type="text"
                      data-testid="executor-model-input"
                      value={config.executorModel ?? ""}
                      onChange={(e) => applyExecutorSelection(config.executorKind, e.target.value)}
                      placeholder="也可直接输入模型名称，如 gpt-6.3-astra"
                      className="w-full rounded border px-2 py-1 font-mono text-[10px] outline-none"
                      style={{
                        background: "var(--alba-panel)",
                        borderColor: "var(--alba-border)",
                        color: "var(--alba-text)",
                      }}
                    />
                    {modelsError && (
                      <div className="text-[9px]" style={{ color: "var(--alba-danger)" }}>
                        {modelsError}
                      </div>
                    )}
                  </div>

                  <label className="flex items-center justify-between text-[10px]">
                    <span style={{ color: "var(--alba-muted)" }}>
                      使用本机已登录 AI 工具（免额外填写密钥）
                    </span>
                    <input
                      type="checkbox"
                      checked={config.executorReuseSubscription}
                      onChange={(e) =>
                        onConfigChange({
                          ...config,
                          executorReuseSubscription: e.target.checked,
                        })
                      }
                    />
                  </label>
                </div>
              )}

              {config.activeSourceTab === "cloud_api" && (
                <div className="space-y-1.5 text-[11px]">
                  <div className="grid grid-cols-2 gap-1.5">
                    <select
                      value={config.cloudProvider}
                      onChange={(e) =>
                        onConfigChange({
                          ...config,
                          cloudProvider: e.target.value as LlmCollaboratorConfig["cloudProvider"],
                        })
                      }
                      className="rounded border px-2 py-1 text-[10px]"
                      style={{
                        background: "var(--alba-panel)",
                        borderColor: "var(--alba-border)",
                        color: "var(--alba-text)",
                      }}
                    >
                      <option value="anthropic">Anthropic 官方</option>
                      <option value="openai">OpenAI 官方</option>
                      <option value="gemini">Google Gemini</option>
                      <option value="deepseek">DeepSeek</option>
                      <option value="openrouter">OpenRouter</option>
                      <option value="custom">自定义兼容地址</option>
                    </select>
                    <input
                      type="text"
                      value={config.cloudModel}
                      onChange={(e) =>
                        onConfigChange({ ...config, cloudModel: e.target.value })
                      }
                      className="rounded border px-2 py-1 font-mono text-[10px]"
                      style={{
                        background: "var(--alba-panel)",
                        borderColor: "var(--alba-border)",
                        color: "var(--alba-text)",
                      }}
                    />
                  </div>
                  <input
                    type="text"
                    value={config.cloudEndpoint}
                    onChange={(e) =>
                      onConfigChange({ ...config, cloudEndpoint: e.target.value })
                    }
                    className="w-full rounded border px-2 py-1 font-mono text-[10px]"
                    style={{
                      background: "var(--alba-panel)",
                      borderColor: "var(--alba-border)",
                      color: "var(--alba-muted)",
                    }}
                  />
                  <label className="flex items-center justify-between text-[10px]">
                    <span style={{ color: "var(--alba-muted)" }}>
                      允许 AI 直接查看当前照片画面
                    </span>
                    <input
                      type="checkbox"
                      checked={config.cloudVisionEnabled}
                      onChange={(e) =>
                        onConfigChange({
                          ...config,
                          cloudVisionEnabled: e.target.checked,
                        })
                      }
                    />
                  </label>
                </div>
              )}

              {config.activeSourceTab === "role_slot" && (
                <div className="space-y-1">
                  {config.roleSlots.map((slot) => {
                    const isSelected = slot.slotId === config.activeSlotId;
                    return (
                      <button
                        key={slot.slotId}
                        type="button"
                        onClick={() =>
                          onConfigChange({ ...config, activeSlotId: slot.slotId })
                        }
                        className="flex w-full items-center justify-between rounded border px-2 py-1.5 text-left text-[10px] transition-colors"
                        style={{
                          background: isSelected
                            ? "var(--alba-accent-soft)"
                            : "var(--alba-panel)",
                          borderColor: isSelected
                            ? "var(--alba-accent)"
                            : "var(--alba-border)",
                        }}
                      >
                        <div>
                          <div className="font-medium" style={{ color: "var(--alba-text)" }}>
                            {slot.title}
                          </div>
                          <div className="font-mono" style={{ color: "var(--alba-muted)" }}>
                            {slot.model} · 思考深度：{slot.thinking === "low" ? "快" : slot.thinking === "medium" ? "均衡" : "深入"}
                          </div>
                        </div>
                        <span
                          className="rounded px-1.5 py-0.5 text-[9px]"
                          style={{
                            background: "var(--alba-surface)",
                            color: "var(--alba-subtle)",
                          }}
                        >
                          {slot.imageTier === "hd-2k"
                            ? "高清图"
                            : slot.imageTier === "light-grid-145kb"
                              ? "轻量图"
                              : "原尺寸"}
                        </span>
                      </button>
                    );
                  })}
                </div>
              )}
            </div>
          )}
        </div>

        {/* 2. 一键品味沙盒开关（自由创作边界） */}
        <div
          className="rounded-lg border px-2.5 py-2"
          style={{
            background: "var(--alba-surface)",
            borderColor: sandbox.sandboxEnabled ? "var(--alba-accent)" : "var(--alba-border)",
          }}
        >
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-1.5 text-[11px] font-medium">
              <ShieldCheck
                size={13}
                style={{
                  color: sandbox.sandboxEnabled ? "var(--alba-accent)" : "var(--alba-muted)",
                }}
              />
              <span>试调模式（不记录偏好）</span>
            </div>
            <Switch
              size="sm"
              label=""
              color="#e2b478"
              checked={sandbox.sandboxEnabled}
              onChange={(checked) =>
                onSandboxChange({
                  ...sandbox,
                  sandboxEnabled: checked,
                })
              }
            />
          </div>
          {!sandbox.sandboxEnabled && (
            <div className="mt-1.5 flex items-center justify-between text-[10px] tabular-nums">
              <span style={{ color: "var(--alba-muted)" }}>
                已学习的个人偏好 {sandbox.personalTasteWeight}% / 风格自由度{" "}
                {sandbox.referenceInspirationWeight}%
              </span>
              <input
                type="range"
                min={0}
                max={100}
                value={sandbox.personalTasteWeight}
                onChange={(e) => {
                  const w = Number(e.target.value);
                  onSandboxChange({
                    ...sandbox,
                    personalTasteWeight: w,
                    referenceInspirationWeight: 100 - w,
                  });
                }}
                className="w-24 accent-[#e2b478]"
              />
            </div>
          )}
        </div>

        {/* 3A. 前台实时对话看调工作态 */}
        {config.workMode === "live_coedit" ? (
          <>
            {/* 所指即所得 Pin-to-AI 画布针点胶囊区 */}
            <div
              data-testid="ai-pins-bar"
              className="rounded-lg border p-2.5"
              style={{
                background: "var(--alba-surface)",
                borderColor: pinModeActive || pins.length > 0 ? "var(--alba-accent)" : "var(--alba-border)",
              }}
            >
              <div className="mb-1.5 flex items-center justify-between text-[11px]">
                <span className="flex items-center gap-1 font-medium">
                  <Crosshair size={12} style={{ color: "var(--alba-accent)" }} />
                  画面标点修图
                </span>
                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    data-testid="toggle-pin-mode-btn"
                    onClick={onTogglePinMode}
                    className="rounded px-1.5 py-0.5 text-[10px] font-medium"
                    style={{
                      background: pinModeActive ? "var(--alba-accent)" : "var(--alba-accent-soft)",
                      color: pinModeActive ? "var(--alba-accent-fg)" : "var(--alba-accent)",
                    }}
                  >
                    {pinModeActive ? "标点中 (P)" : "标点 (P)"}
                  </button>
                  {pins.length > 0 && (
                    <button
                      type="button"
                      onClick={onClearPins}
                      title="清空全部标点"
                      className="rounded p-0.5 hover:opacity-80"
                      style={{ color: "var(--alba-muted)" }}
                    >
                      <Trash2 size={11} />
                    </button>
                  )}
                </div>
              </div>
              {pins.length > 0 ? (
                <div className="flex flex-wrap gap-1">
                  {pins.map((pin) => {
                    const isSel = pin.id === selectedPinId;
                    return (
                      <span
                        key={pin.id}
                        onClick={() => onSelectPin(pin.id)}
                        className="inline-flex cursor-pointer items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] transition-colors"
                        style={{
                          background: isSel ? "var(--alba-accent-soft)" : "var(--alba-panel)",
                          borderColor: isSel ? "var(--alba-accent)" : "var(--alba-border-strong)",
                          color: "var(--alba-text)",
                          opacity: pin.enabled ? 1 : 0.55,
                        }}
                      >
                        <span className="font-mono font-semibold" style={{ color: "var(--alba-accent)" }}>
                          #{pin.index}
                        </span>
                        <span className="max-w-[84px] truncate">{pin.note || "区域"}</span>
                        <span
                          className="font-mono text-[9px]"
                          style={{ color: "var(--alba-muted)" }}
                          title={`位置 (${pin.x.toFixed(2)}, ${pin.y.toFixed(2)})`}
                        >
                          范围 {Math.round(pin.radius * 100)}%
                        </span>
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            onDeletePin(pin.id);
                          }}
                          className="ml-0.5 hover:opacity-80"
                          style={{ color: "var(--alba-subtle)" }}
                        >
                          <X size={10} />
                        </button>
                      </span>
                    );
                  })}
                </div>
              ) : (
                <div className="text-[10px]" style={{ color: "var(--alba-muted)" }}>
                  按 <kbd className="font-mono">P</kbd> 在画布点击标点，发消息时会自动附带标记位置与范围给 AI。
                </div>
              )}
            </div>

            {/* 配方分支树 */}
            <div
              className="rounded-lg border p-2.5"
              style={{
                background: "var(--alba-surface)",
                borderColor: "var(--alba-border)",
              }}
            >
              <div className="mb-1.5 flex items-center justify-between text-[11px]">
                <span className="flex items-center gap-1 font-medium">
                  <GitBranch size={12} style={{ color: "var(--alba-accent)" }} />
                  修图版本
                </span>
                <button
                  type="button"
                  onClick={() => onForkBranch(`新版本 ${branches.length + 1}`)}
                  className="flex items-center gap-0.5 rounded px-1.5 py-0.5 text-[10px]"
                  style={{
                    background: "var(--alba-accent-soft)",
                    color: "var(--alba-accent)",
                  }}
                >
                  <Plus size={11} />
                  新建
                </button>
              </div>
              <div className="space-y-1">
                {branches.map((br) => {
                  const isCurrent = br.id === activeBranchId;
                  return (
                    <button
                      key={br.id}
                      type="button"
                      onClick={() => onSelectBranch(br.id)}
                      className="flex w-full items-center justify-between rounded border px-2 py-1 text-left text-[10px] transition-colors"
                      style={{
                        marginLeft: br.parentId ? 10 : 0,
                        width: br.parentId ? "calc(100% - 10px)" : "100%",
                        background: isCurrent
                          ? "var(--alba-accent-soft)"
                          : "var(--alba-panel)",
                        borderColor: isCurrent
                          ? "var(--alba-accent)"
                          : "var(--alba-border)",
                      }}
                    >
                      <span className="truncate font-medium" style={{ color: "var(--alba-text)" }}>
                        {br.parentId ? "↳ " : "● "}
                        {br.label}
                      </span>
                      <span className="shrink-0 font-mono" style={{ color: "var(--alba-subtle)" }}>
                        {br.createdAt}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* 交互式分镜回放器（Interactive Storyboard）与白盒步骤 */}
            <div
              data-testid="interactive-storyboard"
              className="rounded-lg border p-2.5"
              style={{
                background: "var(--alba-surface)",
                borderColor: "var(--alba-border)",
              }}
            >
              <div className="mb-1.5 flex items-center justify-between text-[11px]">
                <span className="flex items-center gap-1 font-medium">
                  <Layers size={12} style={{ color: "var(--alba-accent)" }} />
                  修图步骤
                </span>
                <span className="font-mono text-[10px] tabular-nums" style={{ color: "var(--alba-accent)" }}>
                  第 {Math.min(storyboardIndex, steps.length)}/{steps.length} 步
                </span>
              </div>

              {/* 播放/暂停 + Step 0 原片 → Step N 时间轴 + 从当前步分叉 */}
              <div
                className="mb-2 space-y-1.5 rounded-md border p-2"
                style={{
                  background: "var(--alba-panel)",
                  borderColor: "var(--alba-border)",
                }}
              >
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    data-testid="storyboard-play-btn"
                    onClick={() => {
                      if (!isPlayingStory && storyboardIndex >= steps.length) {
                        onStoryboardIndexChange(0);
                      }
                      setIsPlayingStory((p) => !p);
                    }}
                    disabled={steps.length === 0}
                    className="flex items-center gap-1 rounded px-2 py-0.5 text-[10px] font-semibold disabled:opacity-40"
                    style={{
                      background: isPlayingStory ? "var(--alba-accent)" : "var(--alba-accent-soft)",
                      color: isPlayingStory ? "var(--alba-accent-fg)" : "var(--alba-accent)",
                    }}
                    title="按顺序在画布上逐步预览修图过程"
                  >
                    {isPlayingStory ? <Pause size={10} /> : <Play size={10} />}
                    {isPlayingStory ? "暂停" : "回放"}
                  </button>
                  <input
                    type="range"
                    data-testid="storyboard-slider"
                    min={0}
                    max={steps.length}
                    step={1}
                    value={Math.min(storyboardIndex, steps.length)}
                    onChange={(e) => {
                      setIsPlayingStory(false);
                      onStoryboardIndexChange(Number(e.target.value));
                    }}
                    className="h-1 flex-1 accent-[#e2b478]"
                  />
                  <button
                    type="button"
                    data-testid="storyboard-fork-btn"
                    onClick={() => {
                      setIsPlayingStory(false);
                      onForkAtStoryboardStep(Math.min(storyboardIndex, steps.length));
                    }}
                    className="flex shrink-0 items-center gap-0.5 rounded border px-1.5 py-0.5 text-[10px]"
                    style={{
                      borderColor: "var(--alba-accent)",
                      color: "var(--alba-accent)",
                    }}
                    title="将当前这一步的效果另存为新版本"
                  >
                    <GitBranch size={10} />
                    另存为新版本
                  </button>
                </div>
                <div className="flex items-center justify-between text-[9px]" style={{ color: "var(--alba-subtle)" }}>
                  <span>原图</span>
                  <span>
                    {storyboardIndex === 0
                      ? "当前展示：原图"
                      : `当前步骤：${steps[storyboardIndex - 1]?.label ?? "最新"}`}
                  </span>
                  <span>第 {steps.length} 步</span>
                </div>
              </div>

              <div className="space-y-1.5">
                {steps.length === 0 ? (
                  <div
                    data-testid="storyboard-empty-state"
                    className="space-y-1.5 rounded border border-dashed px-2.5 py-2.5 text-[10px]"
                    style={{
                      background: "var(--alba-panel)",
                      borderColor: "var(--alba-border-strong)",
                      color: "var(--alba-muted)",
                    }}
                  >
                    <div>
                      当前版本从 <strong style={{ color: "var(--alba-text)" }}>原图</strong> 起步。
                      拖动调色滑块、套用风格预设或向 AI 助手发送需求后，每一步改动都会自动记录于此，支持单独开关或调节强度。
                    </div>
                    {isDemoPhoto && onGenerateDemoStoryboard && (
                      <button
                        type="button"
                        data-testid="generate-demo-storyboard-btn"
                        onClick={onGenerateDemoStoryboard}
                        className="rounded border px-2 py-1 text-[10px] font-medium"
                        style={{
                          borderColor: "var(--alba-accent)",
                          color: "var(--alba-accent)",
                          background: "var(--alba-accent-soft)",
                        }}
                      >
                        生成示例修图步骤（仅演示图）
                      </button>
                    )}
                  </div>
                ) : (
                  steps.map((step, idx) => {
                    const inTimeline = idx < storyboardIndex;
                    const authorTag =
                      step.author === "ai"
                        ? { text: step.modelName ? `AI · ${step.modelName}` : "AI", color: "#e2b478" }
                        : step.author === "mobile"
                          ? { text: "手机灵感", color: "#5fa8d3" }
                          : step.author === "preset"
                            ? { text: "风格/预设", color: "#9ec1cf" }
                            : { text: "手动", color: "#68c78a" };
                    return (
                      <div
                        key={step.id}
                        className="rounded border px-2 py-1.5 transition-opacity"
                        style={{
                          background: "var(--alba-panel)",
                          borderColor:
                            idx + 1 === storyboardIndex ? "var(--alba-accent)" : "var(--alba-border)",
                          opacity: !inTimeline ? 0.38 : step.enabled ? 1 : 0.55,
                        }}
                      >
                        <div className="flex items-center justify-between gap-1.5 text-[11px]">
                          <label className="flex min-w-0 cursor-pointer items-center gap-1.5 font-medium">
                            <input
                              type="checkbox"
                              checked={step.enabled}
                              onChange={() => onToggleStep(step.id)}
                            />
                            <span className="font-mono text-[9px]" style={{ color: "var(--alba-subtle)" }}>
                              #{idx + 1}
                            </span>
                            <span className="truncate">{step.label}</span>
                          </label>
                          <div className="flex shrink-0 items-center gap-1">
                            <span
                              className="max-w-[90px] truncate rounded px-1 py-0 text-[8px] font-semibold"
                              style={{
                                background: "var(--alba-surface)",
                                color: authorTag.color,
                              }}
                              title={step.toolName ? `工具：${step.toolName}` : authorTag.text}
                            >
                              {authorTag.text}
                            </span>
                            <span
                              className="tabular-nums font-mono text-[10px]"
                              style={{ color: "var(--alba-accent)" }}
                            >
                              {step.strength}%
                            </span>
                          </div>
                        </div>
                        <p
                          className="mt-0.5 text-[10px] leading-snug"
                          style={{ color: "var(--alba-muted)" }}
                        >
                          {step.reason}
                        </p>
                        <div className="mt-1 flex items-center gap-2">
                          <input
                            type="range"
                            min={0}
                            max={200}
                            step={5}
                            value={step.strength}
                            disabled={!step.enabled}
                            onChange={(e) =>
                              onStepStrengthChange(step.id, Number(e.target.value))
                            }
                            className="h-1 flex-1 accent-[#e2b478]"
                          />
                          <button
                            type="button"
                            onClick={() => {
                              setIsPlayingStory(false);
                              onStoryboardIndexChange(idx + 1);
                            }}
                            className="shrink-0 rounded px-1 py-0.5 text-[9px]"
                            style={{
                              background: "var(--alba-surface)",
                              color: "var(--alba-muted)",
                            }}
                            title="切换到这一步的效果"
                          >
                            看此步
                          </button>
                        </div>
                      </div>
                    );
                  })
                )}
              </div>
            </div>

            {/* 对话记录（动态绑定当前照片，绝不显示写死的 E009 假诊断） */}
            <div className="space-y-2" data-testid="ai-chat-list">
              {chat.length === 0 ? (
                <div
                  data-testid="ai-chat-empty-guide"
                  className="rounded-lg border px-2.5 py-2 text-[11px]"
                  style={{
                    background: "var(--alba-surface)",
                    borderColor: "var(--alba-border)",
                  }}
                >
                  <div className="mb-1 flex items-center justify-between text-[10px]">
                    <span className="font-medium" style={{ color: "var(--alba-accent)" }}>
                      待命 · {activePhotoName}
                    </span>
                    <span className="font-mono" style={{ color: "var(--alba-subtle)" }}>
                      {activeSlot.model}
                    </span>
                  </div>
                  <p className="m-0 leading-relaxed" style={{ color: "var(--alba-muted)" }}>
                    已连接当前照片 <strong style={{ color: "var(--alba-text)" }}>{activePhotoName}</strong>。
                    直接描述你想要的修图效果（或按 <kbd className="font-mono">P</kbd> 在画面标点指定局部区域），AI 会生成可逐条调节的修图步骤。
                  </p>
                </div>
              ) : (
                chat.map((msg) => (
                  <div
                    key={msg.id}
                    className="rounded-lg border px-2.5 py-2 text-[11px]"
                    style={{
                      background:
                        msg.role === "assistant" ? "var(--alba-surface)" : "var(--alba-accent-soft)",
                      borderColor:
                        msg.role === "assistant" ? "var(--alba-border)" : "var(--alba-accent)",
                    }}
                  >
                    <div className="mb-1 flex items-center justify-between text-[10px]">
                      <span
                        className="font-medium"
                        style={{
                          color:
                            msg.role === "assistant"
                              ? "var(--alba-accent)"
                              : "var(--alba-text)",
                        }}
                      >
                        {msg.role === "assistant" ? msg.modelLabel ?? "AI 助手" : "我"}
                      </span>
                      <span className="font-mono" style={{ color: "var(--alba-subtle)" }}>
                        {msg.timestamp}
                      </span>
                    </div>
                    <p className="m-0 whitespace-pre-wrap leading-relaxed" style={{ color: "var(--alba-text)" }}>
                      {msg.content}
                    </p>
                    {msg.generatedImage && (() => {
                      const img = msg.generatedImage;
                      const canCompare = Boolean(img.fusedWithOriginal && img.rawGeneratedPreviewDataUrl);
                      const showingRaw = Boolean(canCompare && rawPreviewByMsg[msg.id]);
                      const displaySrc =
                        showingRaw && img.rawGeneratedPreviewDataUrl
                          ? img.rawGeneratedPreviewDataUrl
                          : img.previewDataUrl;
                      const dispW = showingRaw ? img.generatedWidth : img.finalWidth;
                      const dispH = showingRaw ? img.generatedHeight : img.finalHeight;
                      return (
                        <div
                          data-testid="codex-image-result-card"
                          className="mt-2 space-y-1.5 rounded-lg border p-2"
                          style={{
                            background: "var(--alba-panel)",
                            borderColor: "var(--alba-border-strong)",
                          }}
                        >
                          {displaySrc && (
                            <img
                              src={displaySrc}
                              alt={showingRaw ? "Codex 原始生图预览" : "原片超清融合预览"}
                              className="max-h-48 w-full rounded border object-contain"
                              style={{ background: "#111", borderColor: "var(--alba-border)" }}
                            />
                          )}
                          {canCompare && (
                            <div className="flex items-center gap-1">
                              <button
                                type="button"
                                data-testid="toggle-fused-preview-btn"
                                onClick={() =>
                                  setRawPreviewByMsg((prev) => ({ ...prev, [msg.id]: false }))
                                }
                                className="flex-1 rounded border py-0.5 text-[9px] font-medium"
                                style={{
                                  background: !showingRaw ? "var(--alba-accent-soft)" : "var(--alba-surface)",
                                  borderColor: !showingRaw ? "var(--alba-accent)" : "var(--alba-border)",
                                  color: !showingRaw ? "var(--alba-accent)" : "var(--alba-muted)",
                                }}
                              >
                                原片超清融合
                              </button>
                              <button
                                type="button"
                                data-testid="toggle-raw-preview-btn"
                                onClick={() =>
                                  setRawPreviewByMsg((prev) => ({ ...prev, [msg.id]: true }))
                                }
                                className="flex-1 rounded border py-0.5 text-[9px] font-medium"
                                style={{
                                  background: showingRaw ? "var(--alba-accent-soft)" : "var(--alba-surface)",
                                  borderColor: showingRaw ? "var(--alba-accent)" : "var(--alba-border)",
                                  color: showingRaw ? "var(--alba-accent)" : "var(--alba-muted)",
                                }}
                              >
                                Codex 原始生图
                              </button>
                            </div>
                          )}
                          <div
                            className="flex flex-wrap items-center justify-between gap-1 text-[9px] tabular-nums"
                            style={{ color: "var(--alba-muted)" }}
                          >
                            <span>
                              {dispW}×{dispH} · {Math.round(img.elapsedMs)} ms
                            </span>
                            {img.fusedWithOriginal && (
                              <span
                                className="rounded px-1 py-0 text-[8px] font-medium"
                                style={{ background: "rgba(104,199,138,0.16)", color: "#68c78a" }}
                              >
                                自动保留原片超清细节
                              </span>
                            )}
                          </div>
                          <div
                            className="truncate font-mono text-[9px]"
                            style={{ color: "var(--alba-subtle)" }}
                            title={img.finalPath}
                          >
                            {img.finalPath}
                          </div>
                          <div className="flex items-center gap-1.5 pt-0.5">
                            {onAddImageToStudio && (
                              <button
                                type="button"
                                data-testid="add-generated-to-studio-btn"
                                onClick={() => onAddImageToStudio(img.finalPath)}
                                className="flex flex-1 items-center justify-center gap-1 rounded border px-2 py-1 text-[9px] font-medium"
                                style={{
                                  background: "var(--alba-accent-soft)",
                                  borderColor: "var(--alba-accent)",
                                  color: "var(--alba-accent)",
                                }}
                              >
                                <ImagePlus size={10} />
                                添加到拼图工坊
                              </button>
                            )}
                            {onCopyFilePath && (
                              <button
                                type="button"
                                data-testid="copy-generated-path-btn"
                                onClick={() => onCopyFilePath(img.finalPath)}
                                className="flex items-center gap-1 rounded border px-2 py-1 text-[9px]"
                                style={{
                                  borderColor: "var(--alba-border-strong)",
                                  color: "var(--alba-text)",
                                }}
                              >
                                <Copy size={10} />
                                复制文件路径
                              </button>
                            )}
                          </div>
                        </div>
                      );
                    })()}
                  </div>
                ))
              )}
            </div>
          </>
        ) : (
          /* 3B. 后台静默批量托管队列工作态 */
          <div className="space-y-2.5">
            <form
              onSubmit={handleCreateBatch}
              className="space-y-1.5 rounded-lg border p-2.5"
              style={{
                background: "var(--alba-surface)",
                borderColor: "var(--alba-border)",
              }}
            >
              <div className="text-[11px] font-medium">新建后台批量处理任务（支持断点续跑）</div>
              <input
                type="text"
                value={newJobName}
                onChange={(e) => setNewJobName(e.target.value)}
                placeholder="任务名称（允许重名）…"
                className="w-full rounded border px-2 py-1 text-[11px] outline-none"
                style={{
                  background: "var(--alba-panel)",
                  borderColor: "var(--alba-border)",
                  color: "var(--alba-text)",
                }}
              />
              <input
                type="text"
                value={newJobGoal}
                onChange={(e) => setNewJobGoal(e.target.value)}
                placeholder="修图目标说明…"
                className="w-full rounded border px-2 py-1 text-[10px] outline-none"
                style={{
                  background: "var(--alba-panel)",
                  borderColor: "var(--alba-border)",
                  color: "var(--alba-muted)",
                }}
              />
              <GlassButton
                type="submit"
                size="sm"
                material="tinted"
                icon={<Plus />}
                iconPosition="start"
                className="w-full bg-[#c98434] text-[11px] text-white dark:bg-[#e2b478] dark:text-[#18181a]"
              >
                加入后台队列
              </GlassButton>
            </form>

            {batchJobs.length === 0 ? (
              <div
                className="rounded-lg border border-dashed p-3 text-center text-[10px]"
                style={{
                  background: "var(--alba-surface)",
                  borderColor: "var(--alba-border)",
                  color: "var(--alba-muted)",
                }}
              >
                当前没有后台批量处理任务。在上方填写任务名称并提交，即可在后台自动处理并支持中断后续跑。
              </div>
            ) : (
              batchJobs.map((job) => {
                const pct = Math.round((job.completedPhotos / Math.max(1, job.totalPhotos)) * 100);
                const isDone = job.status === "done";
                const isRunning = job.status === "running";
                const isCancelling = job.status === "cancelling";
                const statusLabel =
                  job.status === "running"
                    ? "运行中"
                    : job.status === "cancelling"
                      ? "取消中…"
                      : job.status === "paused"
                        ? "已暂停"
                        : job.status === "queued"
                          ? "排队中"
                          : job.status === "done"
                            ? "已完成"
                            : job.status === "partial_failed"
                              ? "部分失败"
                              : job.status === "cancelled"
                                ? "已取消"
                                : "失败";
                return (
                  <div
                    key={job.id}
                    className="rounded-lg border p-2.5"
                    style={{
                      background: "var(--alba-surface)",
                      borderColor:
                        job.lastError || job.status === "failed" || job.status === "partial_failed"
                          ? "var(--alba-danger)"
                          : "var(--alba-border)",
                    }}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <div className="flex items-center gap-1.5">
                          <span className="truncate text-[11px] font-semibold">{job.batchName}</span>
                          <span
                            className="shrink-0 rounded px-1 py-0 font-mono text-[8px]"
                            style={{
                              background: "var(--alba-panel)",
                              color:
                                job.status === "done"
                                  ? "var(--alba-ok)"
                                  : job.status === "failed" || job.status === "partial_failed"
                                    ? "#ffb4ad"
                                    : "var(--alba-accent)",
                            }}
                          >
                            {statusLabel}
                          </span>
                        </div>
                        <div className="font-mono text-[10px]" style={{ color: "var(--alba-muted)" }}>
                          {job.modelLabel} · 并发 {job.concurrency}
                        </div>
                      </div>
                      {!isDone && (
                        <button
                          type="button"
                          disabled={isCancelling}
                          onClick={() => onToggleJobStatus(job.id)}
                          className="rounded border p-1 disabled:opacity-45"
                          style={{
                            borderColor: "var(--alba-border-strong)",
                            color: "var(--alba-accent)",
                          }}
                          title={isCancelling ? "正在等待当前照片安全完成…" : isRunning ? "暂停任务" : "继续执行"}
                        >
                          {isRunning || isCancelling ? <Pause size={12} /> : <Play size={12} />}
                        </button>
                      )}
                    </div>
                    <p className="my-1.5 text-[10px]" style={{ color: "var(--alba-muted)" }}>
                      {job.goalSummary}
                    </p>
                    <div
                      className="h-1.5 w-full overflow-hidden rounded-full"
                      style={{ background: "var(--alba-panel)" }}
                    >
                      <div
                        className="h-full rounded-full transition-all"
                        style={{
                          width: `${pct}%`,
                          background: isRunning
                            ? "var(--alba-accent)"
                            : job.status === "done"
                              ? "var(--alba-ok)"
                              : "var(--alba-subtle)",
                        }}
                      />
                    </div>
                    <div className="mt-1 flex items-center justify-between font-mono text-[10px] tabular-nums">
                      <span style={{ color: "var(--alba-text)" }}>
                        {job.completedPhotos}/{job.totalPhotos} ({pct}%)
                        {job.failedPhotos ? ` · 失败 ${job.failedPhotos}` : ""}
                      </span>
                      <span style={{ color: "var(--alba-subtle)" }}>{job.checkpointId}</span>
                    </div>
                    {job.lastError && (
                      <div className="mt-1 rounded px-1.5 py-1 text-[9px]" style={{ background: "rgba(224,90,79,0.14)", color: "#ffb4ad" }}>
                        错误：{job.lastError}
                      </div>
                    )}
                  </div>
                );
              })
            )}
          </div>
        )}
      </div>

      {/* 底部对话输入框（仅前台实时看调态显示） */}
      {config.workMode === "live_coedit" && (
        <div
          className="space-y-1.5 border-t p-2.5"
          style={{ borderColor: "var(--alba-border)" }}
        >
          {/* 智能调色 / GPT 创意重绘 双模式胶囊切换 */}
          <div
            data-testid="chat-mode-switch"
            className="grid grid-cols-2 gap-1 rounded-full border p-0.5 text-[10px]"
            style={{ background: "var(--alba-surface)", borderColor: "var(--alba-border)" }}
          >
            <button
              type="button"
              data-testid="chat-mode-color"
              onClick={() => setChatMode("color_edit")}
              className="flex items-center justify-center gap-1 rounded-full py-1 font-medium transition-colors"
              style={{
                background: chatMode === "color_edit" ? "var(--alba-accent-soft)" : "transparent",
                color: chatMode === "color_edit" ? "var(--alba-accent)" : "var(--alba-muted)",
              }}
            >
              <Sparkles size={10} />
              智能调色
            </button>
            <button
              type="button"
              data-testid="chat-mode-gpt-image"
              onClick={() => setChatMode("gpt_image")}
              className="flex items-center justify-center gap-1 rounded-full py-1 font-medium transition-colors"
              style={{
                background: chatMode === "gpt_image" ? "var(--alba-accent-soft)" : "transparent",
                color: chatMode === "gpt_image" ? "var(--alba-accent)" : "var(--alba-muted)",
              }}
            >
              <Wand2 size={10} />
              GPT 创意重绘
            </button>
          </div>

          {chatMode === "gpt_image" && (
            <div
              data-testid="gpt-image-controls"
              className="space-y-1.5 rounded-lg border px-2 py-1.5 text-[10px]"
              style={{ background: "var(--alba-surface)", borderColor: "var(--alba-border)" }}
            >
              <div className="flex items-center justify-between gap-1">
                {codexProbe?.available ? (
                  codexImageCatalogPending ? (
                    <span className="truncate text-[9px]" style={{ color: "var(--alba-muted)" }}>
                      正在检测本机 Codex 模型列表…
                    </span>
                  ) : noCodexImageModelAvailable ? (
                    <span className="truncate text-[9px]" style={{ color: "var(--alba-accent)" }}>
                      未找到支持生图的 GPT 模型
                    </span>
                  ) : (
                    <span className="flex min-w-0 items-center gap-1 truncate" style={{ color: "#68c78a" }}>
                      <span className="h-1.5 w-1.5 shrink-0 rounded-full" style={{ background: "#68c78a" }} />
                      <span className="truncate font-mono text-[9px]">
                        Codex · {resolvedCodexImageModel}
                      </span>
                    </span>
                  )
                ) : (
                  <span className="truncate text-[9px]" style={{ color: "var(--alba-muted)" }}>
                    {probingExecutors
                      ? "正在检测本机 Codex 工具…"
                      : "未检测到 Codex，请先安装并登录 Codex 工具"}
                  </span>
                )}
                <select
                  data-testid="gpt-image-aspect-select"
                  aria-label="画面比例"
                  value={aspectRatio}
                  onChange={(e) => setAspectRatio(e.target.value)}
                  className="shrink-0 rounded border px-1 py-0.5 text-[9px] outline-none"
                  style={{
                    background: "var(--alba-panel)",
                    borderColor: "var(--alba-border)",
                    color: "var(--alba-text)",
                  }}
                >
                  <option value="original">保持原图</option>
                  <option value="3:2">3:2</option>
                  <option value="4:3">4:3</option>
                  <option value="16:9">16:9</option>
                  <option value="1:1">1:1</option>
                </select>
              </div>
              <div className="flex items-center gap-1.5">
                <span className="shrink-0 text-[9px]" style={{ color: "var(--alba-muted)" }}>
                  生图模型
                </span>
                <select
                  data-testid="gpt-image-model-select"
                  aria-label="选择生图模型"
                  value={resolvedCodexImageModel ?? ""}
                  disabled={codexImageCatalogPending || noCodexImageModelAvailable}
                  onChange={(e) => {
                    setImageModelError(null);
                    onConfigChange({ ...config, codexImageModel: e.target.value });
                  }}
                  className="min-w-0 flex-1 rounded border px-1.5 py-0.5 font-mono text-[9px] outline-none disabled:opacity-60"
                  style={{
                    background: "var(--alba-panel)",
                    borderColor: "var(--alba-border)",
                    color: "var(--alba-text)",
                  }}
                >
                  {codexImageCatalogPending ? (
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
              </div>
              {(noCodexImageModelAvailable || imageModelError) && (
                <div
                  data-testid="gpt-image-no-model-notice"
                  className="rounded border px-1.5 py-1 text-[9px]"
                  style={{
                    background: "rgba(226, 180, 120, 0.12)",
                    borderColor: "var(--alba-accent)",
                    color: "var(--alba-accent)",
                  }}
                >
                  {imageModelError ?? "当前未检测到支持生图的 Codex GPT 模型，请检查本机 Codex 配置"}
                </div>
              )}
              <label className="flex items-start justify-between gap-2">
                <span className="leading-tight">
                  <span className="block font-medium" style={{ color: "var(--alba-text)" }}>
                    自动融合原片超清细节
                  </span>
                  <span className="block text-[9px]" style={{ color: "var(--alba-muted)" }}>
                    保留原片高像素光学细节，仅重绘你描述的区域
                  </span>
                </span>
                <input
                  type="checkbox"
                  data-testid="gpt-image-fuse-checkbox"
                  checked={superFuseWithOriginal}
                  onChange={(e) => setSuperFuseWithOriginal(e.target.checked)}
                  className="mt-0.5"
                />
              </label>
              {enabledPinCount > 0 && (
                <div className="text-[9px]" style={{ color: "var(--alba-accent)" }}>
                  将自动带入画布上已打好的 {enabledPinCount} 个标点位置说明
                </div>
              )}
              {!activePhotoPath && (
                <div className="text-[9px]" style={{ color: "var(--alba-subtle)" }}>
                  当前为演示图，提交后将按文字描述直接生成。
                </div>
              )}
            </div>
          )}

          <div className="flex flex-wrap gap-1">
            {(chatMode === "gpt_image" ? QUICK_IMAGE_PROMPTS : QUICK_PROMPTS).map((q) => (
              <button
                key={q}
                type="button"
                onClick={() => {
                  if (chatMode === "gpt_image") {
                    setPromptInput(q);
                  } else {
                    onSendPrompt(q);
                  }
                }}
                className="rounded-full border px-2 py-0.5 text-[10px] transition-colors hover:opacity-90"
                style={{
                  background: "var(--alba-surface)",
                  borderColor: "var(--alba-border)",
                  color: "var(--alba-muted)",
                }}
              >
                {q.slice(0, 12)}
              </button>
            ))}
          </div>
          <form onSubmit={handleSubmitChat} className="flex items-center gap-2">
            <input
              type="text"
              data-testid="ai-chat-input"
              value={promptInput}
              onChange={(e) => setPromptInput(e.target.value)}
              placeholder={
                chatMode === "gpt_image"
                  ? "描述你想重绘或生成的创意画面…"
                  : "告诉 AI 助手你想要的光影与色调…"
              }
              className="h-8 min-w-0 flex-1 rounded-full border px-3 text-[11px] outline-none"
              style={{
                background: "var(--alba-surface)",
                borderColor: "var(--alba-border-strong)",
                color: "var(--alba-text)",
              }}
            />
            <GlassButton
              type="submit"
              size="sm"
              material="tinted"
              disabled={
                chatMode === "gpt_image" &&
                (generatingImage || codexImageCatalogPending || noCodexImageModelAvailable || !resolvedCodexImageModel)
              }
              aria-label={chatMode === "gpt_image" ? "生成并融合" : "发送给 AI 助手"}
              title={chatMode === "gpt_image" ? "调用 Codex GPT 生成并融合" : "发送并实时更新画面"}
              icon={chatMode === "gpt_image" ? <Wand2 /> : <Send />}
              className="w-8 !px-0 bg-[#c98434] text-white dark:bg-[#e2b478] dark:text-[#18181a]"
            />
          </form>
        </div>
      )}
    </aside>
  );
};
