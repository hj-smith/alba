import React, { useEffect, useMemo, useState } from "react";
import { BookOpen, CheckCircle2, Copy, MessageSquarePlus, RefreshCw, Shield, X } from "lucide-react";
import { GlassButton } from "@/components/liquid-glass";
import { sanitizeFeedbackText } from "../lib/storyboardEngine";
import { albaBridge } from "../lib/tauriBridge";
import { useAccessibleModal } from "../lib/useAccessibleModal";
import type { CanvasTelemetry, DevelopRecipe } from "../types/alba";

const BUILTIN_THIRD_PARTY_NOTICES = `# Alba（晨曦）开源许可与第三方声明

Alba 核心工程遵循 MIT OR Apache-2.0 双许可，原片始终保持只读。

## 1. liquid-glass (MIT License)
- 来源：https://github.com/bilalgursen/liquid-glass
- 许可：MIT License（保留原始版权与许可声明，位于 apps/ui/src/components/liquid-glass/）
- 用途：桌面端 Apple 级液态玻璃折射透镜与物理微动控件原语。

## 2. 前端核心开源依赖
- React / React DOM (MIT License)
- Tailwind CSS (MIT License)
- Lucide React Icons (ISC License)
- @ui-sdk/react / Radix UI Primitives (MIT License)
- Vite / TypeScript (MIT / Apache-2.0 License)

## 3. 桌面引擎与色彩管线核心依赖（随 Tauri 发行包提供）
- Tauri v2 (MIT OR Apache-2.0)
- wgpu / naga (MIT OR Apache-2.0)
- Tokio / Serde / SQLite (MIT / Apache-2.0 / Public Domain)
- RAW 解码、ICC/DCP 色彩管理与图像处理底层生态组件（详见随安装包分发的 THIRD_PARTY_NOTICES.md）。
`;

interface FeedbackUpdaterModalProps {
  open: boolean;
  telemetry: CanvasTelemetry;
  recipe: DevelopRecipe;
  onClose: () => void;
}

interface TauriShaderReport {
  valid: boolean;
  uniform_bytes: number;
  entry_points: string[];
  hlsl_sm51_ok: boolean;
  hlsl_bytes: number;
  elapsed_ms: number;
  error: string | null;
}

const APP_VERSION = "0.1.0";

interface NoticeSection {
  title: string | null;
  body: string;
  defaultOpen: boolean;
}

function splitNoticesMarkdown(md: string): NoticeSection[] {
  const normalized = md.replace(/\r\n/g, "\n");
  const lines = normalized.split("\n");
  const sections: NoticeSection[] = [];
  let currentTitle: string | null = null;
  let buf: string[] = [];

  const flush = () => {
    const body = buf.join("\n").trim();
    if (currentTitle !== null || body.length > 0) {
      const isHugeAppendix =
        body.length > 18000 ||
        Boolean(currentTitle && /附录\s*A|完整清单/i.test(currentTitle));
      sections.push({
        title: currentTitle,
        body,
        defaultOpen: !isHugeAppendix,
      });
    }
    buf = [];
  };

  for (const line of lines) {
    if (line.startsWith("## ")) {
      flush();
      currentTitle = line.slice(3).trim();
    } else {
      buf.push(line);
    }
  }
  flush();
  return sections;
}

function renderInlineMarkdown(text: string): React.ReactNode {
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return parts.map((part, i) => {
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return (
        <strong key={i} className="font-semibold" style={{ color: "var(--alba-text)" }}>
          {part.slice(2, -2)}
        </strong>
      );
    }
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      return (
        <code
          key={i}
          className="rounded px-1 py-0 font-mono text-[9.5px]"
          style={{ background: "var(--alba-surface)", color: "var(--alba-accent)" }}
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    return <React.Fragment key={i}>{part}</React.Fragment>;
  });
}

const StructuredMarkdownBlock: React.FC<{ body: string }> = React.memo(({ body }) => {
  const nodes = useMemo(() => {
    const lines = body.split("\n");
    const out: React.ReactNode[] = [];
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      if (!line.trim()) {
        i++;
        continue;
      }
      if (line.trim().startsWith("```")) {
        i++;
        const codeLines: string[] = [];
        while (i < lines.length && !lines[i].trim().startsWith("```")) {
          codeLines.push(lines[i]);
          i++;
        }
        i++;
        out.push(
          <pre
            key={`code-${out.length}`}
            className="my-1.5 overflow-x-auto rounded border p-2 font-mono text-[9.5px] leading-snug whitespace-pre-wrap"
            style={{
              background: "var(--alba-panel)",
              borderColor: "var(--alba-border)",
              color: "var(--alba-muted)",
            }}
          >
            {codeLines.join("\n")}
          </pre>,
        );
        continue;
      }
      if (line.startsWith("# ")) {
        out.push(
          <h3 key={`h1-${out.length}`} className="mt-1 mb-1.5 text-[12.5px] font-semibold">
            {renderInlineMarkdown(line.slice(2).trim())}
          </h3>,
        );
        i++;
        continue;
      }
      if (line.startsWith("### ")) {
        out.push(
          <h4
            key={`h3-${out.length}`}
            className="mt-2.5 mb-1 text-[11px] font-semibold"
            style={{ color: "var(--alba-accent)" }}
          >
            {renderInlineMarkdown(line.slice(4).trim())}
          </h4>,
        );
        i++;
        continue;
      }
      if (/^---+$/.test(line.trim())) {
        out.push(
          <hr
            key={`hr-${out.length}`}
            className="my-2 border-0 border-t"
            style={{ borderColor: "var(--alba-border)" }}
          />,
        );
        i++;
        continue;
      }
      if (line.trim().startsWith("|") && line.trim().endsWith("|")) {
        const tableLines: string[] = [];
        while (i < lines.length && lines[i].trim().startsWith("|") && lines[i].trim().endsWith("|")) {
          tableLines.push(lines[i].trim());
          i++;
        }
        const parseRow = (row: string) =>
          row
            .slice(1, -1)
            .split("|")
            .map((c) => c.trim());
        const header = tableLines.length > 0 ? parseRow(tableLines[0]) : [];
        const hasSep =
          tableLines.length > 1 && parseRow(tableLines[1]).every((c) => /^:?-+:?$/.test(c));
        const rows = (hasSep ? tableLines.slice(2) : tableLines.slice(1)).map(parseRow);
        out.push(
          <div key={`tbl-${out.length}`} className="my-1.5 overflow-x-auto rounded border" style={{ borderColor: "var(--alba-border)" }}>
            <table className="w-full border-collapse text-left text-[9.5px]">
              {header.length > 0 && (
                <thead>
                  <tr style={{ background: "var(--alba-surface)" }}>
                    {header.map((cell, ci) => (
                      <th
                        key={ci}
                        className="border-b px-2 py-1 font-semibold"
                        style={{ borderColor: "var(--alba-border)" }}
                      >
                        {renderInlineMarkdown(cell)}
                      </th>
                    ))}
                  </tr>
                </thead>
              )}
              <tbody>
                {rows.map((r, ri) => (
                  <tr
                    key={ri}
                    className="border-b last:border-b-0"
                    style={{ borderColor: "var(--alba-border)" }}
                  >
                    {r.map((cell, ci) => (
                      <td key={ci} className="px-2 py-1 align-top" style={{ color: "var(--alba-muted)" }}>
                        {renderInlineMarkdown(cell)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>,
        );
        continue;
      }
      if (/^[-*]\s+/.test(line.trim())) {
        const items: string[] = [];
        while (i < lines.length && /^[-*]\s+/.test(lines[i].trim())) {
          items.push(lines[i].trim().replace(/^[-*]\s+/, ""));
          i++;
        }
        out.push(
          <ul key={`ul-${out.length}`} className="my-1 list-disc space-y-0.5 pl-4 text-[10.5px]">
            {items.map((it, ii) => (
              <li key={ii} style={{ color: "var(--alba-muted)" }}>
                {renderInlineMarkdown(it)}
              </li>
            ))}
          </ul>,
        );
        continue;
      }
      const paraLines: string[] = [];
      while (
        i < lines.length &&
        lines[i].trim() !== "" &&
        !lines[i].startsWith("#") &&
        !lines[i].trim().startsWith("```") &&
        !lines[i].trim().startsWith("|") &&
        !/^[-*]\s+/.test(lines[i].trim()) &&
        !/^---+$/.test(lines[i].trim())
      ) {
        paraLines.push(lines[i]);
        i++;
      }
      out.push(
        <p key={`p-${out.length}`} className="my-1 text-[10.5px] leading-relaxed" style={{ color: "var(--alba-muted)" }}>
          {renderInlineMarkdown(paraLines.join(" "))}
        </p>,
      );
    }
    return out;
  }, [body]);

  return <>{nodes}</>;
});

export const FeedbackUpdaterModal: React.FC<FeedbackUpdaterModalProps> = ({
  open,
  telemetry,
  recipe,
  onClose,
}) => {
  const [activeTab, setActiveTab] = useState<"feedback" | "notices">("feedback");
  const [title, setTitle] = useState("");
  const [summary, setSummary] = useState("");
  const [includeRecipe, setIncludeRecipe] = useState(true);
  const [bundlePreview, setBundlePreview] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [updaterStatus, setUpdaterStatus] = useState<string>(
    `当前版本 v${APP_VERSION}（暂未开启自动更新）· 可前往官网发布页下载新版本`,
  );
  const [shaderStatus, setShaderStatus] = useState<string | null>(null);
  const [noticesMarkdown, setNoticesMarkdown] = useState<string>(BUILTIN_THIRD_PARTY_NOTICES);
  const [noticesSource, setNoticesSource] = useState<"builtin" | "desktop">("builtin");
  const [noticesLoading, setNoticesLoading] = useState(false);

  const dialogRef = useAccessibleModal<HTMLDivElement>(open, onClose);
  const noticeSections = useMemo(() => splitNoticesMarkdown(noticesMarkdown), [noticesMarkdown]);

  useEffect(() => {
    if (!open || activeTab !== "notices") return;
    if (!albaBridge.isDesktop()) {
      setNoticesMarkdown(BUILTIN_THIRD_PARTY_NOTICES);
      setNoticesSource("builtin");
      return;
    }
    let cancelled = false;
    setNoticesLoading(true);
    void albaBridge
      .getThirdPartyNotices()
      .then((res) => {
        if (cancelled) return;
        if (res.ok && res.data.notices_markdown.trim().length > 0) {
          setNoticesMarkdown(res.data.notices_markdown);
          setNoticesSource("desktop");
        } else {
          setNoticesMarkdown(BUILTIN_THIRD_PARTY_NOTICES);
          setNoticesSource("builtin");
        }
      })
      .finally(() => {
        if (!cancelled) setNoticesLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [activeTab, open]);

  if (!open) return null;

  const isTauriRuntime =
    typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;

  const handleValidateShader = async () => {
    if (!isTauriRuntime) {
      setShaderStatus("网页预览模式暂不支持桌面画面渲染自检，请在桌面端使用");
      return;
    }
    try {
      const { invoke } = await import("@tauri-apps/api/core");
      const res = await invoke<TauriShaderReport>("validate_shared_wgsl");
      setShaderStatus(
        res.valid
          ? `画面渲染自检通过（用时 ${res.elapsed_ms.toFixed(1)} ms）`
          : `自检发现异常：${res.error}`,
      );
    } catch (err) {
      setShaderStatus(`调用失败：${String(err)}`);
    }
  };

  const handleCheckUpdate = () => {
    setUpdaterStatus(
      `当前版本 v${APP_VERSION}（暂未开启自动更新，不会在后台静默升级）。如需更新，请前往官网发布页手动下载安装包。`,
    );
  };

  const handleBuildFeedback = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleanTitle = sanitizeFeedbackText(title.trim() || "暗房交互建议");
    const cleanSummary = sanitizeFeedbackText(summary.trim() || "请补充具体现象或期望体验");
    const cleanRecipeJson = sanitizeFeedbackText(JSON.stringify(recipe, null, 2));

    const payload = {
      title: cleanTitle,
      summary: cleanSummary,
      include_recipe: includeRecipe,
      recipe_json: cleanRecipeJson,
      gpu_backend: sanitizeFeedbackText(`${telemetry.backend} (${telemetry.adapterName})`),
      fps_p95_ms: telemetry.submitP95Ms,
    };

    if (isTauriRuntime) {
      try {
        const { invoke } = await import("@tauri-apps/api/core");
        const res = await invoke<{ sanitized_markdown: string }>(
          "prepare_feedback_bundle",
          { draft: payload },
        );
        // 统一再过一遍前端全量脱敏，确保同行多处密钥和绝对路径零遗漏
        setBundlePreview(sanitizeFeedbackText(res.sanitized_markdown));
        return;
      } catch {
        // 后端不可用时使用本地同源脱敏模板
      }
    }

    const fallbackMd = sanitizeFeedbackText(
      [
        `### ${payload.title}`,
        payload.summary,
        "",
        `- 版本：Alba v${APP_VERSION}`,
        `- 渲染后端：${payload.gpu_backend}`,
        `- CPU 提交耗时：p50 ${telemetry.submitP50Ms} ms / p95 ${telemetry.submitP95Ms} ms`,
        `- 呈现帧率：${telemetry.fps !== null ? `${telemetry.fps} FPS (${telemetry.presentIntervalMs ?? "-"} ms)` : "空闲无样本"}`,
        `- Uniform：${telemetry.uniformBytes} B（零像素 IPC）`,
        includeRecipe ? `\n\`\`\`json\n${payload.recipe_json}\n\`\`\`` : "",
      ].join("\n"),
    );
    setBundlePreview(fallbackMd);
  };

  const handleCopyBundle = async () => {
    if (!bundlePreview) return;
    try {
      await navigator.clipboard.writeText(bundlePreview);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // 忽略剪贴板权限错误
    }
  };

  return (
    <div
      className="alba-modal-backdrop fixed inset-0 z-50 flex items-center justify-center p-4"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="feedback-modal-title"
        tabIndex={-1}
        onClick={(e) => e.stopPropagation()}
        className="alba-modal-surface flex max-h-[84vh] w-full max-w-2xl flex-col overflow-hidden rounded-2xl p-4 outline-none"
      >
        <div className="mb-3 flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <MessageSquarePlus size={16} style={{ color: "var(--alba-accent)" }} />
            <span id="feedback-modal-title" className="text-[13px] font-semibold">
              一键诊断与反馈 (v{APP_VERSION})
            </span>
          </div>
          <button
            type="button"
            aria-label="关闭弹窗"
            onClick={onClose}
            style={{ color: "var(--alba-muted)" }}
          >
            <X size={15} />
          </button>
        </div>

        {/* 页签切换：版本反馈 / 开源许可与第三方声明 */}
        <div
          className="mb-3 flex items-center gap-1.5 rounded-xl border p-1 text-[11px]"
          style={{
            background: "var(--alba-surface)",
            borderColor: "var(--alba-border)",
          }}
        >
          <button
            type="button"
            data-testid="feedback-tab-main"
            onClick={() => setActiveTab("feedback")}
            className="flex flex-1 items-center justify-center gap-1.5 rounded-lg px-2.5 py-1.5 font-medium transition-colors"
            style={{
              background: activeTab === "feedback" ? "var(--alba-accent-soft)" : "transparent",
              color: activeTab === "feedback" ? "var(--alba-accent)" : "var(--alba-muted)",
            }}
          >
            <MessageSquarePlus size={12} />
            诊断、更新与反馈
          </button>
          <button
            type="button"
            data-testid="feedback-tab-notices"
            onClick={() => setActiveTab("notices")}
            className="flex flex-1 items-center justify-center gap-1.5 rounded-lg px-2.5 py-1.5 font-medium transition-colors"
            style={{
              background: activeTab === "notices" ? "var(--alba-accent-soft)" : "transparent",
              color: activeTab === "notices" ? "var(--alba-accent)" : "var(--alba-muted)",
            }}
          >
            <BookOpen size={12} />
            开源许可说明
          </button>
        </div>

        {activeTab === "notices" ? (
          <div className="space-y-2 text-[11px]" data-testid="third-party-notices-panel">
            <div className="flex items-center justify-between text-[10px]" style={{ color: "var(--alba-muted)" }}>
              <span>
                {noticesLoading
                  ? "正在读取开源许可说明…"
                  : noticesSource === "desktop"
                    ? "来源：随桌面端应用附带的开源许可说明文件"
                    : "来源：内置开源许可与第三方声明（含 liquid-glass 许可归属）"}
              </span>
            </div>
            <div
              data-testid="third-party-notices-rendered"
              className="max-h-[58vh] space-y-2 overflow-y-auto rounded-lg border p-3 leading-relaxed"
              style={{
                background: "var(--alba-canvas)",
                borderColor: "var(--alba-border)",
                color: "var(--alba-text)",
              }}
            >
              {noticeSections.map((sec, idx) =>
                sec.title === null ? (
                  <div key={`intro-${idx}`}>
                    <StructuredMarkdownBlock body={sec.body} />
                  </div>
                ) : (
                  <details
                    key={`sec-${idx}`}
                    open={sec.defaultOpen}
                    className="rounded-lg border"
                    style={{
                      background: "var(--alba-panel)",
                      borderColor: "var(--alba-border)",
                    }}
                  >
                    <summary className="cursor-pointer select-none px-3 py-1.5 text-[11px] font-semibold">
                      {sec.title}
                      {!sec.defaultOpen && (
                        <span
                          className="ml-2 font-normal text-[9.5px]"
                          style={{ color: "var(--alba-subtle)" }}
                        >
                          （点击展开完整列表）
                        </span>
                      )}
                    </summary>
                    <div
                      className="border-t px-3 py-2"
                      style={{
                        borderColor: "var(--alba-border)",
                        contentVisibility: "auto",
                        containIntrinsicSize: "auto 320px",
                      }}
                    >
                      <StructuredMarkdownBlock body={sec.body} />
                    </div>
                  </details>
                ),
              )}
            </div>
          </div>
        ) : (
        <>

        {/* 诚实版本状态 & WGSL 自检 */}
        <div
          className="mb-3 space-y-2 rounded-lg border p-3 text-[11px]"
          style={{
            background: "var(--alba-surface)",
            borderColor: "var(--alba-border)",
          }}
        >
          <div className="flex items-center justify-between gap-2">
            <span className="flex items-center gap-1.5" style={{ color: "var(--alba-muted)" }}>
              <RefreshCw size={12} className="shrink-0" style={{ color: "var(--alba-accent)" }} />
              {updaterStatus}
            </span>
            <button
              type="button"
              onClick={handleCheckUpdate}
              className="shrink-0 rounded border px-2 py-0.5 text-[10px]"
              style={{ borderColor: "var(--alba-border-strong)" }}
            >
              检查新版本
            </button>
          </div>
          <div className="flex items-center justify-between gap-2">
            <span className="flex items-center gap-1.5">
              <Shield size={12} className="shrink-0" style={{ color: "var(--alba-ok)" }} />
              {shaderStatus ?? "画面渲染引擎状态正常，可点击右侧执行完整性自检"}
            </span>
            <button
              type="button"
              onClick={handleValidateShader}
              className="shrink-0 rounded border px-2 py-0.5 text-[10px]"
              style={{ borderColor: "var(--alba-border-strong)" }}
            >
              画面渲染自检
            </button>
          </div>
        </div>

        {/* 一键脱敏反馈表单 */}
        <form onSubmit={handleBuildFeedback} className="space-y-2 text-[11px]">
          <input
            type="text"
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            placeholder="简述问题或功能建议标题…"
            className="w-full rounded border px-2.5 py-1.5 outline-none"
            style={{
              background: "var(--alba-surface)",
              borderColor: "var(--alba-border)",
              color: "var(--alba-text)",
            }}
          />
          <textarea
            rows={3}
            value={summary}
            onChange={(e) => setSummary(e.target.value)}
            placeholder="描述遇到的问题或建议（会自动去除个人隐私、密钥与本机路径，绝不包含原片）…"
            className="w-full rounded border px-2.5 py-1.5 outline-none"
            style={{
              background: "var(--alba-surface)",
              borderColor: "var(--alba-border)",
              color: "var(--alba-text)",
            }}
          />
          <div className="flex items-center justify-between">
            <label className="flex items-center gap-1.5 text-[11px]">
              <input
                type="checkbox"
                checked={includeRecipe}
                onChange={(e) => setIncludeRecipe(e.target.checked)}
              />
              <span>附带当前修图方案参数（不含原片）</span>
            </label>
            <GlassButton
              type="submit"
              size="sm"
              material="tinted"
              icon={<CheckCircle2 />}
              iconPosition="start"
              className="bg-[#733f07] px-3.5 text-[11px] text-white dark:bg-[#e2b478] dark:text-[#18181a]"
            >
              导出故障诊断包
            </GlassButton>
          </div>
        </form>

        {bundlePreview && (
          <div className="mt-3 space-y-1.5">
            <div className="flex items-center justify-between text-[10px]">
              <span style={{ color: "var(--alba-muted)" }}>
                以下诊断包已去除个人隐私、密钥与本机路径（不含原片）：
              </span>
              <button
                type="button"
                onClick={handleCopyBundle}
                className="flex items-center gap-1 rounded border px-2 py-0.5 text-[10px]"
                style={{ borderColor: "var(--alba-border-strong)", color: "var(--alba-accent)" }}
              >
                <Copy size={10} />
                {copied ? "已复制" : "复制诊断包"}
              </button>
            </div>
            <pre
              className="max-h-40 overflow-auto rounded border p-2.5 font-mono text-[10px] whitespace-pre-wrap"
              style={{
                background: "var(--alba-canvas)",
                borderColor: "var(--alba-border)",
                color: "var(--alba-muted)",
              }}
            >
              {bundlePreview}
            </pre>
          </div>
        )}
        </>
        )}
      </div>
    </div>
  );
};
