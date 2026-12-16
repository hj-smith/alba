import React, { useState } from "react";
import {
  Bot,
  Cloud,
  Cpu,
  GitBranch,
  Layers,
  Pause,
  Play,
  Plus,
  Send,
  ShieldCheck,
  Sliders,
  Sparkles,
  Terminal,
  X,
} from "lucide-react";
import type {
  AiChatEntry,
  AiWhiteboxStep,
  BatchQueueJob,
  LlmCollaboratorConfig,
  LlmSourceType,
  RecipeBranch,
  TasteSandboxConfig,
} from "../types/alba";
import { albaBridge } from "../lib/tauriBridge";

interface AiCollaboratorDrawerProps {
  open: boolean;
  config: LlmCollaboratorConfig;
  steps: AiWhiteboxStep[];
  chat: AiChatEntry[];
  branches: RecipeBranch[];
  activeBranchId: string;
  batchJobs: BatchQueueJob[];
  sandbox: TasteSandboxConfig;
  onClose: () => void;
  onConfigChange: (next: LlmCollaboratorConfig) => void;
  onToggleStep: (stepId: string) => void;
  onStepStrengthChange: (stepId: string, strength: number) => void;
  onSendPrompt: (prompt: string) => void;
  onSelectBranch: (branchId: string) => void;
  onForkBranch: (label: string) => void;
  onToggleJobStatus: (jobId: string) => void;
  onAddBatchJob: (name: string, goal: string) => void;
  onSandboxChange: (next: TasteSandboxConfig) => void;
}

const SOURCE_TABS: Array<{ id: LlmSourceType; label: string; icon: React.ReactNode }> = [
  { id: "local_gateway", label: "本地网关", icon: <Cpu size={12} /> },
  { id: "local_executor", label: "本地执行器", icon: <Terminal size={12} /> },
  { id: "cloud_api", label: "官方云端", icon: <Cloud size={12} /> },
  { id: "role_slot", label: "角色插槽", icon: <Sliders size={12} /> },
];

const QUICK_PROMPTS = [
  "晨曦雪山通透：压雪峰高光、提松林暗部",
  "胶片电影感：Kodak 2383 + 柔和反差",
  "蓝调冷清：色温偏冷、保护暗部不死黑",
  "分叉新方案：高反差黑白银盐 PK",
];

/**
 * 一等核心「云端大模型暗房协作者」可折叠抽屉：
 * - 四类来源自由配置（Magpie/llama-swap 本地网关、Claude/Codex/Antigravity/Pi 执行器、官方云端 API、角色插槽热切）
 * - 双工作态切换：前台实时对话看调（60fps 可见白盒步骤） ⇄ 后台静默批量托管队列（断点续跑）
 * - 白盒参数步骤开关/强度、配方分支树与一键品味沙盒
 */
export const AiCollaboratorDrawer: React.FC<AiCollaboratorDrawerProps> = ({
  open,
  config,
  steps,
  chat,
  branches,
  activeBranchId,
  batchJobs,
  sandbox,
  onClose,
  onConfigChange,
  onToggleStep,
  onStepStrengthChange,
  onSendPrompt,
  onSelectBranch,
  onForkBranch,
  onToggleJobStatus,
  onAddBatchJob,
  onSandboxChange,
}) => {
  const [promptInput, setPromptInput] = useState("");
  const [newJobName, setNewJobName] = useState("");
  const [newJobGoal, setNewJobGoal] = useState("组内曝光白平衡拉齐 + AgX 保护高光 + 生成双分支");
  const [probeMsg, setProbeMsg] = useState<string | null>(null);
  const [configCollapsed, setConfigCollapsed] = useState(false);

  if (!open) return null;

  const activeSlot =
    config.roleSlots.find((s) => s.slotId === config.activeSlotId) ?? config.roleSlots[0];

  const handleSubmitChat = (e: React.FormEvent) => {
    e.preventDefault();
    const text = promptInput.trim();
    if (!text) return;
    onSendPrompt(text);
    setPromptInput("");
  };

  const handleDiscoverGateway = async () => {
    if (albaBridge.isDesktop()) {
      setProbeMsg(`正在探测 ${config.gatewayUrl}/models …`);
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
          setProbeMsg(`在线 · ${res.url}（拉取 ${res.models.length} 个实时模型路由）`);
        } else {
          setProbeMsg(`未检测到在线模型：${res.error ?? "返回列表为空"}`);
        }
        return;
      } catch (err) {
        setProbeMsg(`网关探测失败：${String(err)}`);
        return;
      }
    }
    setProbeMsg(
      `已就绪 ${config.gatewayUrl}/models（预设 ${config.gatewayModels.length} 个多模态/推理路由）`,
    );
  };

  const handleCreateBatch = (e: React.FormEvent) => {
    e.preventDefault();
    const name = newJobName.trim() || "后台静默批修任务";
    onAddBatchJob(name, newJobGoal.trim() || "自动选片与白盒显影");
    setNewJobName("");
  };

  return (
    <aside
      className="flex h-full w-[336px] shrink-0 flex-col border-l"
      style={{
        background: "var(--alba-panel)",
        borderColor: "var(--alba-border)",
      }}
    >
      {/* 头部标题 + 工作态双切换 */}
      <div
        className="border-b px-3 py-2.5"
        style={{ borderColor: "var(--alba-border)" }}
      >
        <div className="mb-2 flex items-center justify-between">
          <div className="flex items-center gap-1.5">
            <Bot size={15} style={{ color: "var(--alba-accent)" }} />
            <span className="text-[12px] font-semibold">云端大模型暗房协作者</span>
            <span
              className="rounded px-1.5 py-0.5 text-[9px] font-semibold"
              style={{
                background: "var(--alba-accent-soft)",
                color: "var(--alba-accent)",
              }}
            >
              alba-llm
            </span>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded p-1 transition-colors hover:opacity-80"
            style={{ color: "var(--alba-muted)" }}
            title="折叠协作者抽屉 (A)"
          >
            <X size={14} />
          </button>
        </div>

        {/* 双工作态：前台实时看调 vs 后台静默托管 */}
        <div
          className="grid grid-cols-2 gap-1 rounded-lg p-0.5 text-[11px]"
          style={{ background: "var(--alba-surface)" }}
        >
          <button
            type="button"
            onClick={() => onConfigChange({ ...config, workMode: "live_coedit" })}
            className="rounded-md px-2 py-1 font-medium transition-colors"
            style={{
              background:
                config.workMode === "live_coedit" ? "var(--alba-accent)" : "transparent",
              color:
                config.workMode === "live_coedit"
                  ? "var(--alba-accent-fg)"
                  : "var(--alba-muted)",
            }}
          >
            前台实时对话看调
          </button>
          <button
            type="button"
            onClick={() => onConfigChange({ ...config, workMode: "headless_batch" })}
            className="rounded-md px-2 py-1 font-medium transition-colors"
            style={{
              background:
                config.workMode === "headless_batch" ? "var(--alba-accent)" : "transparent",
              color:
                config.workMode === "headless_batch"
                  ? "var(--alba-accent-fg)"
                  : "var(--alba-muted)",
            }}
          >
            后台静默托管队列 ({batchJobs.length})
          </button>
        </div>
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
              <div className="grid grid-cols-4 gap-1">
                {SOURCE_TABS.map((tab) => (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => onConfigChange({ ...config, activeSourceTab: tab.id })}
                    className="flex flex-col items-center gap-0.5 rounded px-1 py-1 text-[10px] transition-colors"
                    style={{
                      background:
                        config.activeSourceTab === tab.id
                          ? "var(--alba-accent-soft)"
                          : "var(--alba-panel)",
                      color:
                        config.activeSourceTab === tab.id
                          ? "var(--alba-accent)"
                          : "var(--alba-muted)",
                    }}
                  >
                    {tab.icon}
                    <span>{tab.label}</span>
                  </button>
                ))}
              </div>

              {config.activeSourceTab === "local_gateway" && (
                <div className="space-y-1.5 text-[11px]">
                  <div className="flex items-center gap-1">
                    <input
                      type="text"
                      value={config.gatewayUrl}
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
                      拉取模型
                    </button>
                  </div>
                  <select
                    value={config.selectedGatewayModel}
                    onChange={(e) => {
                      const model = e.target.value;
                      const nextSlots = config.roleSlots.map((s) =>
                        s.slotId === config.activeSlotId
                          ? { ...s, source: "local_gateway" as const, model, provider: "Magpie / llama-swap" }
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
                <div className="space-y-1.5 text-[11px]">
                  <div className="grid grid-cols-4 gap-1">
                    {(["claude", "codex", "antigravity", "pi"] as const).map((ex) => (
                      <button
                        key={ex}
                        type="button"
                        onClick={() => {
                          const modelMap = {
                            claude: "claude-opus-5-5",
                            codex: "gpt-6.3-astra",
                            antigravity: "gemini-4-neon",
                            pi: "pi-acp-bridge",
                          };
                          const nextSlots = config.roleSlots.map((s) =>
                            s.slotId === config.activeSlotId
                              ? {
                                  ...s,
                                  source: "local_executor" as const,
                                  provider: `${ex.toUpperCase()} 本地执行器`,
                                  model: modelMap[ex],
                                }
                              : s,
                          );
                          onConfigChange({
                            ...config,
                            executorKind: ex,
                            roleSlots: nextSlots,
                          });
                        }}
                        className="rounded border py-1 text-[10px] font-medium uppercase"
                        style={{
                          background:
                            config.executorKind === ex
                              ? "var(--alba-accent-soft)"
                              : "var(--alba-panel)",
                          borderColor:
                            config.executorKind === ex
                              ? "var(--alba-accent)"
                              : "var(--alba-border)",
                          color:
                            config.executorKind === ex
                              ? "var(--alba-accent)"
                              : "var(--alba-text)",
                        }}
                      >
                        {ex}
                      </button>
                    ))}
                  </div>
                  <label className="flex items-center justify-between text-[10px]">
                    <span style={{ color: "var(--alba-muted)" }}>
                      直连本机已登录订阅额度（免重复购 API Key）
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
                      <option value="anthropic">Anthropic Official</option>
                      <option value="openai">OpenAI Responses</option>
                      <option value="gemini">Google Gemini API</option>
                      <option value="deepseek">DeepSeek API</option>
                      <option value="openrouter">OpenRouter</option>
                      <option value="custom">自定义兼容端点</option>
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
                      显式开启多模态视觉输入 (image: true)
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
                            {slot.model} · {slot.thinking}
                          </div>
                        </div>
                        <span
                          className="rounded px-1.5 py-0.5 text-[9px]"
                          style={{
                            background: "var(--alba-surface)",
                            color: "var(--alba-subtle)",
                          }}
                        >
                          {slot.imageTier}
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
              <span>品味沙盒（屏蔽历史惯性探索）</span>
            </div>
            <button
              type="button"
              onClick={() =>
                onSandboxChange({
                  ...sandbox,
                  sandboxEnabled: !sandbox.sandboxEnabled,
                })
              }
              className="rounded-full px-2 py-0.5 text-[10px] font-semibold transition-colors"
              style={{
                background: sandbox.sandboxEnabled
                  ? "var(--alba-accent)"
                  : "var(--alba-panel)",
                color: sandbox.sandboxEnabled
                  ? "var(--alba-accent-fg)"
                  : "var(--alba-muted)",
              }}
            >
              {sandbox.sandboxEnabled ? "沙盒已开" : "已关"}
            </button>
          </div>
          {!sandbox.sandboxEnabled && (
            <div className="mt-1.5 flex items-center justify-between text-[10px] tabular-nums">
              <span style={{ color: "var(--alba-muted)" }}>
                个人品味 {sandbox.personalTasteWeight}% / 大师灵感{" "}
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
                  配方分支树 (.alba.json)
                </span>
                <button
                  type="button"
                  onClick={() => onForkBranch(`新分支 ${branches.length + 1}`)}
                  className="flex items-center gap-0.5 rounded px-1.5 py-0.5 text-[10px]"
                  style={{
                    background: "var(--alba-accent-soft)",
                    color: "var(--alba-accent)",
                  }}
                >
                  <Plus size={11} />
                  分叉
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

            {/* 模型执行的白盒参数步骤 */}
            <div
              className="rounded-lg border p-2.5"
              style={{
                background: "var(--alba-surface)",
                borderColor: "var(--alba-border)",
              }}
            >
              <div className="mb-1.5 flex items-center justify-between text-[11px]">
                <span className="flex items-center gap-1 font-medium">
                  <Layers size={12} style={{ color: "var(--alba-accent)" }} />
                  白盒调修步骤（60fps 实时可控）
                </span>
                <span className="text-[10px]" style={{ color: "var(--alba-subtle)" }}>
                  {steps.filter((s) => s.enabled).length}/{steps.length} 启用
                </span>
              </div>
              <div className="space-y-1.5">
                {steps.map((step) => (
                  <div
                    key={step.id}
                    className="rounded border px-2 py-1.5"
                    style={{
                      background: "var(--alba-panel)",
                      borderColor: "var(--alba-border)",
                      opacity: step.enabled ? 1 : 0.55,
                    }}
                  >
                    <div className="flex items-center justify-between gap-2 text-[11px]">
                      <label className="flex cursor-pointer items-center gap-1.5 font-medium">
                        <input
                          type="checkbox"
                          checked={step.enabled}
                          onChange={() => onToggleStep(step.id)}
                        />
                        <span>{step.label}</span>
                      </label>
                      <span
                        className="tabular-nums font-mono text-[10px]"
                        style={{ color: "var(--alba-accent)" }}
                      >
                        {step.strength}%
                      </span>
                    </div>
                    <p
                      className="mt-0.5 text-[10px] leading-snug"
                      style={{ color: "var(--alba-muted)" }}
                    >
                      {step.reason}
                    </p>
                    <input
                      type="range"
                      min={0}
                      max={100}
                      value={step.strength}
                      disabled={!step.enabled}
                      onChange={(e) =>
                        onStepStrengthChange(step.id, Number(e.target.value))
                      }
                      className="mt-1 h-1 w-full accent-[#e2b478]"
                    />
                  </div>
                ))}
              </div>
            </div>

            {/* 对话记录 */}
            <div className="space-y-2">
              {chat.map((msg) => (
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
                      {msg.role === "assistant" ? msg.modelLabel ?? "云端主创" : "摄影师"}
                    </span>
                    <span className="font-mono" style={{ color: "var(--alba-subtle)" }}>
                      {msg.timestamp}
                    </span>
                  </div>
                  <p className="m-0 leading-relaxed" style={{ color: "var(--alba-text)" }}>
                    {msg.content}
                  </p>
                </div>
              ))}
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
              <div className="text-[11px] font-medium">新建后台静默托管任务（无头断点续跑）</div>
              <input
                type="text"
                value={newJobName}
                onChange={(e) => setNewJobName(e.target.value)}
                placeholder="任务批次名（允许重名）…"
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
                placeholder="调修目标与验收规范…"
                className="w-full rounded border px-2 py-1 text-[10px] outline-none"
                style={{
                  background: "var(--alba-panel)",
                  borderColor: "var(--alba-border)",
                  color: "var(--alba-muted)",
                }}
              />
              <button
                type="submit"
                className="flex w-full items-center justify-center gap-1 rounded py-1 text-[11px] font-medium"
                style={{
                  background: "var(--alba-accent)",
                  color: "var(--alba-accent-fg)",
                }}
              >
                <Plus size={12} />
                加入后台静默队列
              </button>
            </form>

            {batchJobs.map((job) => {
              const pct = Math.round((job.completedPhotos / Math.max(1, job.totalPhotos)) * 100);
              return (
                <div
                  key={job.id}
                  className="rounded-lg border p-2.5"
                  style={{
                    background: "var(--alba-surface)",
                    borderColor: "var(--alba-border)",
                  }}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="truncate text-[11px] font-semibold">{job.batchName}</div>
                      <div className="font-mono text-[10px]" style={{ color: "var(--alba-muted)" }}>
                        {job.modelLabel} · 并发 {job.concurrency}
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => onToggleJobStatus(job.id)}
                      className="rounded border p-1"
                      style={{
                        borderColor: "var(--alba-border-strong)",
                        color: "var(--alba-accent)",
                      }}
                      title={job.status === "running" ? "暂停任务" : "继续执行"}
                    >
                      {job.status === "running" ? <Pause size={12} /> : <Play size={12} />}
                    </button>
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
                        background:
                          job.status === "running" ? "var(--alba-accent)" : "var(--alba-subtle)",
                      }}
                    />
                  </div>
                  <div className="mt-1 flex items-center justify-between font-mono text-[10px] tabular-nums">
                    <span style={{ color: "var(--alba-text)" }}>
                      {job.completedPhotos}/{job.totalPhotos} ({pct}%)
                    </span>
                    <span style={{ color: "var(--alba-subtle)" }}>{job.checkpointId}</span>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* 底部对话输入框（仅前台实时看调态显示） */}
      {config.workMode === "live_coedit" && (
        <div
          className="border-t p-2.5"
          style={{ borderColor: "var(--alba-border)" }}
        >
          <div className="mb-1.5 flex flex-wrap gap-1">
            {QUICK_PROMPTS.map((q) => (
              <button
                key={q}
                type="button"
                onClick={() => onSendPrompt(q)}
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
          <form onSubmit={handleSubmitChat} className="flex items-center gap-1.5">
            <input
              type="text"
              value={promptInput}
              onChange={(e) => setPromptInput(e.target.value)}
              placeholder="告诉主创大脑想要的光影气质…"
              className="min-w-0 flex-1 rounded-md border px-2.5 py-1.5 text-[11px] outline-none"
              style={{
                background: "var(--alba-surface)",
                borderColor: "var(--alba-border-strong)",
                color: "var(--alba-text)",
              }}
            />
            <button
              type="submit"
              className="rounded-md p-1.5 transition-opacity hover:opacity-90"
              style={{
                background: "var(--alba-accent)",
                color: "var(--alba-accent-fg)",
              }}
              title="发送并实时驱动 60fps 显影画布"
            >
              <Send size={13} />
            </button>
          </form>
        </div>
      )}
    </aside>
  );
};
