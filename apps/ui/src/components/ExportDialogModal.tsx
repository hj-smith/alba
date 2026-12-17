import React, { useEffect, useState } from "react";
import { AlertCircle, AlertTriangle, CheckCircle2, Download, FolderOutput, X } from "lucide-react";
import { GlassButton } from "@/components/liquid-glass";
import { albaBridge } from "../lib/tauriBridge";
import { useAccessibleModal } from "../lib/useAccessibleModal";
import {
  hasActiveOpticalLab,
  type AiProgramSpec,
  type DevelopRecipe,
  type ExportColorSpace,
  type ExportFormat,
  type ExportOptions,
  type ExportSharpenPreset,
  type OpticalLabConfig,
  type PhotoAsset,
} from "../types/alba";

const LAST_EXPORT_DIR_STORAGE_KEY = "alba_last_export_dir_v1";

function readLastExportDir(): string | null {
  try {
    const raw = localStorage.getItem(LAST_EXPORT_DIR_STORAGE_KEY);
    return raw && raw.trim().length > 0 ? raw.trim() : null;
  } catch {
    return null;
  }
}

function writeLastExportDir(dir: string): void {
  try {
    const trimmed = dir.trim();
    if (trimmed) localStorage.setItem(LAST_EXPORT_DIR_STORAGE_KEY, trimmed);
  } catch {
    // 忽略本地存储配额限制
  }
}

function resolveDefaultExportDir(photoFilePath?: string, fallbackFolder?: string | null): string {
  const remembered = readLastExportDir();
  if (remembered) return remembered;
  const fromPhoto = photoFilePath ? photoFilePath.replace(/[\\/][^\\/]+$/, "") : "";
  const baseDir =
    fromPhoto && fromPhoto !== photoFilePath
      ? fromPhoto
      : fallbackFolder
        ? fallbackFolder.replace(/[\\/]+$/, "")
        : "";
  if (baseDir) {
    const sep = baseDir.includes("\\") ? "\\" : "/";
    return `${baseDir}${sep}Alba_Exports`;
  }
  return "Alba_Exports";
}

interface ExportDialogModalProps {
  open: boolean;
  photo: PhotoAsset;
  defaultFolder?: string | null;
  branchId: string;
  branchLabel: string;
  recipe: DevelopRecipe;
  opticalLab?: OpticalLabConfig;
  aiProgram?: AiProgramSpec;
  sceneWidth?: number;
  sceneHeight?: number;
  onClose: () => void;
  onExportCanvasBlob: (
    mimeType: string,
    quality: number,
    maxLongEdge: number,
  ) => Promise<Blob | null>;
  onToast: (msg: string) => void;
}

const FORMAT_OPTIONS: Array<{
  id: ExportFormat;
  label: string;
  ext: string;
  mime: string;
  lossy: boolean;
  bitNote: string;
  tag?: string;
  supportedSpaces: ExportColorSpace[];
  fixedColorSpaceNote?: string;
  recommendedColorSpace: ExportColorSpace;
}> = [
  {
    id: "jpeg",
    label: "JPEG",
    ext: "jpg",
    mime: "image/jpeg",
    lossy: true,
    bitNote: "通用分享",
    supportedSpaces: ["srgb", "display-p3", "adobe-rgb"],
    recommendedColorSpace: "srgb",
  },
  {
    id: "tiff16",
    label: "TIFF 16 位",
    ext: "tif",
    mime: "image/png",
    lossy: false,
    bitNote: "印刷母版（无损）",
    supportedSpaces: ["srgb", "display-p3", "adobe-rgb", "prophoto"],
    recommendedColorSpace: "adobe-rgb",
  },
  {
    id: "png16",
    label: "PNG 16 位",
    ext: "png",
    mime: "image/png",
    lossy: false,
    bitNote: "高清无损存档",
    supportedSpaces: ["srgb", "display-p3", "adobe-rgb", "prophoto"],
    recommendedColorSpace: "display-p3",
  },
  {
    id: "webp",
    label: "WebP",
    ext: "webp",
    mime: "image/webp",
    lossy: true,
    bitNote: "网页轻巧",
    supportedSpaces: ["srgb", "display-p3"],
    recommendedColorSpace: "srgb",
  },
  {
    id: "psd16",
    label: "PSD 16 位",
    ext: "psd",
    mime: "image/png",
    lossy: false,
    bitNote: "Photoshop 专用",
    tag: "PS",
    supportedSpaces: ["srgb", "display-p3", "adobe-rgb", "prophoto"],
    recommendedColorSpace: "adobe-rgb",
  },
  {
    id: "avif",
    label: "AVIF 标准",
    ext: "avif",
    mime: "image/avif",
    lossy: true,
    bitNote: "小体积高清",
    supportedSpaces: ["srgb", "display-p3"],
    recommendedColorSpace: "srgb",
  },
  {
    id: "avif10",
    label: "AVIF 广色域",
    ext: "avif",
    mime: "image/avif",
    lossy: true,
    bitNote: "广色域高清",
    tag: "P3",
    supportedSpaces: ["srgb", "display-p3"],
    recommendedColorSpace: "display-p3",
  },
  {
    id: "avif-pq",
    label: "AVIF HDR（高亮）",
    ext: "avif",
    mime: "image/avif",
    lossy: true,
    bitNote: "广色域高清高亮",
    tag: "HDR",
    supportedSpaces: [],
    fixedColorSpaceNote: "此格式自动使用标准 HDR 广色域",
    recommendedColorSpace: "display-p3",
  },
  {
    id: "avif-hlg",
    label: "AVIF HDR（兼容）",
    ext: "avif",
    mime: "image/avif",
    lossy: true,
    bitNote: "HDR 兼容显示",
    tag: "HDR",
    supportedSpaces: [],
    fixedColorSpaceNote: "此格式自动使用兼容 HDR 广色域",
    recommendedColorSpace: "display-p3",
  },
  {
    id: "exr",
    label: "OpenEXR 标准",
    ext: "exr",
    mime: "image/png",
    lossy: false,
    bitNote: "影视后期母版",
    tag: "后期",
    supportedSpaces: [],
    fixedColorSpaceNote: "此格式自动保留影视后期宽色域数据",
    recommendedColorSpace: "prophoto",
  },
  {
    id: "exr32",
    label: "OpenEXR 高精度",
    ext: "exr",
    mime: "image/png",
    lossy: false,
    bitNote: "影视最高精度母版",
    tag: "高精度",
    supportedSpaces: [],
    fixedColorSpaceNote: "此格式自动保留最高精度影视母版数据",
    recommendedColorSpace: "prophoto",
  },
  {
    id: "ultrahdr",
    label: "Ultra HDR",
    ext: "jpg",
    mime: "image/jpeg",
    lossy: true,
    bitNote: "手机高亮显示",
    tag: "HDR",
    supportedSpaces: ["srgb", "display-p3"],
    recommendedColorSpace: "display-p3",
  },
];

const COLOR_SPACES: Array<{ id: ExportColorSpace; label: string; desc: string }> = [
  { id: "srgb", label: "sRGB（标准）", desc: "网页与社交平台通用，不易偏色" },
  { id: "display-p3", label: "Display P3", desc: "苹果与现代广色域屏，色彩更鲜艳" },
  { id: "adobe-rgb", label: "AdobeRGB", desc: "专业冲印与印刷专用" },
  { id: "prophoto", label: "ProPhoto", desc: "无损存档与后期母版专用" },
];

const LONG_EDGE_PRESETS = [
  { value: 0, label: "原分辨率" },
  { value: 4096, label: "4K (4096px)" },
  { value: 2560, label: "2.5K (2560px)" },
  { value: 1920, label: "FullHD (1920px)" },
];

const SHARPEN_PRESETS: Array<{ id: ExportSharpenPreset; label: string }> = [
  { id: "none", label: "关闭" },
  { id: "screen-low", label: "屏幕 · 柔和" },
  { id: "screen-std", label: "屏幕 · 标准" },
  { id: "glossy-high", label: "光面纸 · 锐利" },
  { id: "fine-art", label: "艺术微喷" },
];

export const ExportDialogModal: React.FC<ExportDialogModalProps> = ({
  open,
  photo,
  defaultFolder = null,
  branchId,
  branchLabel,
  recipe,
  opticalLab,
  aiProgram,
  sceneWidth = 1600,
  sceneHeight = 1066,
  onClose,
  onExportCanvasBlob,
  onToast,
}) => {
  const [options, setOptions] = useState<ExportOptions>(() => ({
    format: "jpeg",
    colorSpace: "srgb",
    quality: 94,
    maxLongEdge: 0,
    sharpen: "screen-std",
    outputDir: resolveDefaultExportDir(photo.filePath, defaultFolder),
    filenameSuffix: "_alba",
  }));
  const [dirTouched, setDirTouched] = useState(false);
  const [busy, setBusy] = useState(false);
  const [resultNote, setResultNote] = useState<string | null>(null);
  const [resultIsError, setResultIsError] = useState(false);
  const [resultIsWarning, setResultIsWarning] = useState(false);
  const [lastWrittenPath, setLastWrittenPath] = useState<string | null>(null);
  const dialogRef = useAccessibleModal<HTMLDivElement>(open, onClose);

  useEffect(() => {
    if (!open) {
      setDirTouched(false);
      return;
    }
    if (!dirTouched) {
      const nextDir = resolveDefaultExportDir(photo.filePath, defaultFolder);
      setOptions((prev) => (prev.outputDir === nextDir ? prev : { ...prev, outputDir: nextDir }));
    }
  }, [open, photo.filePath, defaultFolder, dirTouched]);

  if (!open) return null;

  const isNativeRealExport = albaBridge.isDesktop() && Boolean(photo.filePath);
  const fmtMeta = FORMAT_OPTIONS.find((f) => f.id === options.format) ?? FORMAT_OPTIONS[0];
  const baseName = photo.filename.replace(/\.[^.]+$/, "");
  const previewFilename = `${baseName}${options.filenameSuffix}.${fmtMeta.ext}`;

  const handleSelectFormat = (f: (typeof FORMAT_OPTIONS)[number]) => {
    setOptions((prev) => {
      const nextSpace =
        f.supportedSpaces.length > 0 && !f.supportedSpaces.includes(prev.colorSpace)
          ? f.recommendedColorSpace
          : f.recommendedColorSpace;
      return {
        ...prev,
        format: f.id,
        colorSpace: nextSpace,
      };
    });
  };

  const handleExport = async () => {
    setBusy(true);
    setResultNote(null);
    setResultIsError(false);
    setResultIsWarning(false);
    try {
      if (isNativeRealExport && photo.filePath) {
        const sep = options.outputDir.includes("\\") ? "\\" : "/";
        const cleanDir = options.outputDir.replace(/[\\/]+$/, "");
        writeLastExportDir(cleanDir);
        const outPath = `${cleanDir}${sep}${previewFilename}`;
        const opticalActive = hasActiveOpticalLab(opticalLab);
        const res = await albaBridge.exportPhoto(
          photo.filePath,
          outPath,
          recipe,
          options.format,
          options.quality,
          {
            colorSpace: options.colorSpace,
            maxLongEdge: options.maxLongEdge,
            sharpen: options.sharpen,
            branchId,
            opticalLab: opticalActive ? opticalLab : undefined,
            aiProgram: aiProgram && Object.keys(aiProgram).length > 0 ? aiProgram : undefined,
          },
        );
        const dimNote =
          res.width && res.height ? ` · ${res.width}×${res.height}` : "";
        setLastWrittenPath(res.written_path || res.output_dir || null);
        if (res.gallery_published === false && res.gallery_warning) {
          const warnMsg = `照片已保存（${res.written_path || res.output_dir}），但同步至手机看片失败：${res.gallery_warning}`;
          setResultIsWarning(true);
          setResultNote(warnMsg);
          onToast(warnMsg);
        } else {
          const msg = `导出完成（${fmtMeta.label}${dimNote} · 用时 ${res.elapsed_ms.toFixed(0)} ms）→ ${res.written_path || res.output_dir}`;
          setResultIsWarning(false);
          setResultNote(msg);
          onToast(msg);
        }
      } else {
        // 演示合成图或浏览器预览：如实从实时 WebGPU 画布封装下载
        const blob = await onExportCanvasBlob(
          fmtMeta.mime,
          options.quality,
          options.maxLongEdge,
        );
        if (!blob) {
          setResultIsError(true);
          setResultNote("未能读取当前画面，请切回调色视图后重试");
          return;
        }
        const dlExt =
          blob.type === "image/jpeg"
            ? "jpg"
            : blob.type === "image/webp"
              ? "webp"
              : blob.type === "image/avif"
                ? "avif"
                : "png";
        const dlName = `${baseName}${options.filenameSuffix}.${dlExt}`;
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = dlName;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1500);

        const sizeKb = (blob.size / 1024).toFixed(1);
        const msg = `已通过浏览器下载保存演示图：${dlName}（${sceneWidth}×${sceneHeight} 演示画布 · ${sizeKb} KB）`;
        setLastWrittenPath(null);
        setResultNote(msg);
        onToast(`已下载演示图 ${dlName} (${sizeKb} KB)`);
      }
    } catch (err) {
      setResultIsError(true);
      setResultNote(`导出失败：${String(err)}`);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      className="alba-modal-backdrop fixed inset-0 z-50 flex items-center justify-center p-4"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
      data-testid="export-dialog-modal"
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="export-modal-title"
        tabIndex={-1}
        onClick={(e) => e.stopPropagation()}
        className="alba-modal-surface w-full max-w-[640px] overflow-hidden rounded-2xl outline-none"
        style={{
          color: "var(--alba-text)",
        }}
      >
        {/* 顶栏 */}
        <div
          className="flex items-center justify-between border-b px-4 py-3"
          style={{ borderColor: "var(--alba-border)" }}
        >
          <div className="flex items-center gap-2">
            <Download size={15} style={{ color: "var(--alba-accent)" }} />
            <div>
              <div id="export-modal-title" className="text-[13px] font-semibold">导出照片 (Ctrl+E)</div>
              <div className="font-mono text-[10px]" style={{ color: "var(--alba-muted)" }}>
                {photo.filename} · 版本「{branchLabel}」 → {previewFilename}
              </div>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded p-1 hover:opacity-80"
            style={{ color: "var(--alba-muted)" }}
          >
            <X size={15} />
          </button>
        </div>

        <div className="max-h-[75vh] space-y-4 overflow-y-auto p-4">
          {/* 诚实演示图提示：无真实 filePath 时绝不误导显示磁盘输出目录和“原分辨率” */}
          {!isNativeRealExport && (
            <div
              data-testid="export-demo-honesty-banner"
              className="flex items-start gap-2 rounded-lg border px-3 py-2 text-[11px]"
              style={{
                background: "rgba(226, 180, 120, 0.12)",
                borderColor: "var(--alba-accent)",
                color: "var(--alba-text)",
              }}
            >
              <AlertCircle size={14} className="mt-0.5 shrink-0" style={{ color: "var(--alba-accent)" }} />
              <div>
                <div className="font-semibold" style={{ color: "var(--alba-accent)" }}>
                  当前为内置演示图（{sceneWidth}×{sceneHeight}），将通过浏览器下载保存
                </div>
                <div className="text-[10px]" style={{ color: "var(--alba-muted)" }}>
                  演示图不包含相机原片数据，不会写入下方文件夹。打开本机照片文件夹后，即可按原分辨率导出无损与高清格式。
                </div>
              </div>
            </div>
          )}

          {/* 1. 12 种专业输出格式 */}
          <div>
            <div className="mb-1.5 flex items-center justify-between text-[11px] font-semibold">
              <span style={{ color: "var(--alba-muted)" }}>
                输出格式（分享 / 无损 / 高亮 HDR / 后期母版）
              </span>
              <span className="text-[10px]" style={{ color: "var(--alba-accent)" }}>
                .{fmtMeta.ext}
              </span>
            </div>
            <div className="grid grid-cols-4 gap-1.5">
              {FORMAT_OPTIONS.map((f) => {
                const active = options.format === f.id;
                return (
                  <button
                    key={f.id}
                    type="button"
                    data-testid={`export-fmt-${f.id}`}
                    onClick={() => handleSelectFormat(f)}
                    className="rounded-lg border px-2 py-1.5 text-left transition-colors"
                    style={{
                      background: active ? "var(--alba-accent-soft)" : "var(--alba-surface)",
                      borderColor: active ? "var(--alba-accent)" : "var(--alba-border)",
                    }}
                  >
                    <div className="flex items-center justify-between gap-1">
                      <span
                        className="truncate text-[11px] font-semibold"
                        style={{ color: active ? "var(--alba-accent)" : "var(--alba-text)" }}
                      >
                        {f.label}
                      </span>
                      {f.tag && (
                        <span
                          className="shrink-0 rounded px-1 font-mono text-[8px] font-bold"
                          style={{
                            background: active ? "var(--alba-accent)" : "var(--alba-panel)",
                            color: active ? "var(--alba-accent-fg)" : "var(--alba-accent)",
                          }}
                        >
                          {f.tag}
                        </span>
                      )}
                    </div>
                    <div className="truncate text-[9px]" style={{ color: "var(--alba-subtle)" }}>
                      {f.bitNote}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* 2. 色彩空间能力矩阵（自动禁用当前格式不支持的色域组合！） */}
          <div>
            <div className="mb-1.5 flex items-center justify-between text-[11px] font-semibold">
              <span style={{ color: "var(--alba-muted)" }}>色彩空间</span>
              {fmtMeta.fixedColorSpaceNote && (
                <span className="text-[10px] font-normal" style={{ color: "var(--alba-accent)" }}>
                  {fmtMeta.fixedColorSpaceNote}
                </span>
              )}
            </div>
            <div className="grid grid-cols-2 gap-1.5">
              {COLOR_SPACES.map((cs) => {
                const supported = fmtMeta.supportedSpaces.includes(cs.id);
                const active = supported && options.colorSpace === cs.id;
                return (
                  <button
                    key={cs.id}
                    type="button"
                    disabled={!supported}
                    data-testid={`export-cs-${cs.id}`}
                    onClick={() => supported && setOptions((prev) => ({ ...prev, colorSpace: cs.id }))}
                    title={
                      supported
                        ? cs.desc
                        : `${fmtMeta.label} 不支持 ${cs.label}（${fmtMeta.fixedColorSpaceNote ?? "请选择其他格式"}）`
                    }
                    className="flex items-center justify-between rounded-lg border px-2.5 py-1.5 text-left disabled:cursor-not-allowed disabled:opacity-35"
                    style={{
                      background: active ? "var(--alba-accent-soft)" : "var(--alba-surface)",
                      borderColor: active ? "var(--alba-accent)" : "var(--alba-border)",
                    }}
                  >
                    <span
                      className="text-[11px] font-medium"
                      style={{ color: active ? "var(--alba-accent)" : "var(--alba-text)" }}
                    >
                      {cs.label}
                    </span>
                    <span className="truncate text-[9px]" style={{ color: "var(--alba-subtle)" }}>
                      {supported ? cs.desc : `${fmtMeta.label} 不支持`}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* 3. 画质 & 锐化 */}
          <div className="grid grid-cols-2 gap-3">
            <div
              className="rounded-lg border p-2.5"
              style={{
                background: "var(--alba-surface)",
                borderColor: "var(--alba-border)",
              }}
            >
              <div className="mb-1 flex items-center justify-between text-[11px]">
                <span style={{ color: "var(--alba-muted)" }}>图片画质</span>
                <span className="font-mono font-semibold tabular-nums" style={{ color: "var(--alba-accent)" }}>
                  {fmtMeta.lossy ? `${options.quality}%` : "无损 100%"}
                </span>
              </div>
              <input
                type="range"
                min={60}
                max={100}
                disabled={!fmtMeta.lossy}
                value={fmtMeta.lossy ? options.quality : 100}
                onChange={(e) =>
                  setOptions((prev) => ({ ...prev, quality: Number(e.target.value) }))
                }
                className="w-full accent-[var(--alba-accent)]"
              />
            </div>

            <div
              className="rounded-lg border p-2.5"
              style={{
                background: "var(--alba-surface)",
                borderColor: "var(--alba-border)",
              }}
            >
              <div className="mb-1 text-[11px]" style={{ color: "var(--alba-muted)" }}>
                输出锐化
              </div>
              <select
                value={options.sharpen}
                onChange={(e) =>
                  setOptions((prev) => ({
                    ...prev,
                    sharpen: e.target.value as ExportSharpenPreset,
                  }))
                }
                className="w-full rounded border px-2 py-1 text-[11px] outline-none"
                style={{
                  background: "var(--alba-panel)",
                  borderColor: "var(--alba-border)",
                  color: "var(--alba-text)",
                }}
              >
                {SHARPEN_PRESETS.map((sp) => (
                  <option key={sp.id} value={sp.id}>
                    {sp.label}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {/* 4. 长边分辨率限制 */}
          <div>
            <div className="mb-1.5 text-[11px] font-semibold" style={{ color: "var(--alba-muted)" }}>
              长边尺寸限制
            </div>
            <div className="grid grid-cols-4 gap-1.5">
              {LONG_EDGE_PRESETS.map((p) => {
                const active = options.maxLongEdge === p.value;
                const label =
                  p.value === 0 && !isNativeRealExport
                    ? `演示尺寸 (${sceneWidth}px)`
                    : p.label;
                return (
                  <button
                    key={p.value}
                    type="button"
                    onClick={() => setOptions((prev) => ({ ...prev, maxLongEdge: p.value }))}
                    className="rounded border py-1 text-[10px] font-medium"
                    style={{
                      background: active ? "var(--alba-accent-soft)" : "var(--alba-surface)",
                      borderColor: active ? "var(--alba-accent)" : "var(--alba-border)",
                      color: active ? "var(--alba-accent)" : "var(--alba-text)",
                    }}
                  >
                    {label}
                  </button>
                );
              })}
            </div>
          </div>

          {/* 5. 输出目录与后缀（仅真实本地 RAW 原片显示磁盘直写目录） */}
          <div className={isNativeRealExport ? "grid grid-cols-[1fr_140px] gap-2" : "grid grid-cols-1 gap-2"}>
            {isNativeRealExport && (
              <div>
                <div className="mb-1 flex items-center gap-1 text-[10px]" style={{ color: "var(--alba-muted)" }}>
                  <FolderOutput size={11} />
                  输出文件夹
                </div>
                <div className="flex items-center gap-1">
                  <input
                    type="text"
                    data-testid="export-output-dir-input"
                    value={options.outputDir}
                    onChange={(e) => {
                      setDirTouched(true);
                      setOptions((prev) => ({ ...prev, outputDir: e.target.value }));
                    }}
                    className="min-w-0 flex-1 rounded border px-2.5 py-1.5 font-mono text-[11px] outline-none"
                    style={{
                      background: "var(--alba-surface)",
                      borderColor: "var(--alba-border)",
                      color: "var(--alba-text)",
                    }}
                  />
                  <button
                    type="button"
                    onClick={async () => {
                      try {
                        const picked = await albaBridge.pickExportFolder();
                        if (picked) {
                          setDirTouched(true);
                          writeLastExportDir(picked);
                          setOptions((prev) => ({ ...prev, outputDir: picked }));
                        }
                      } catch {
                        // 忽略取消
                      }
                    }}
                    className="shrink-0 rounded border px-2.5 py-1.5 text-[11px] font-medium"
                    style={{
                      background: "var(--alba-surface)",
                      borderColor: "var(--alba-border-strong)",
                      color: "var(--alba-text)",
                    }}
                  >
                    浏览…
                  </button>
                </div>
              </div>
            )}
            <div>
              <div className="mb-1 text-[10px]" style={{ color: "var(--alba-muted)" }}>
                文件名后缀
              </div>
              <input
                type="text"
                value={options.filenameSuffix}
                onChange={(e) =>
                  setOptions((prev) => ({ ...prev, filenameSuffix: e.target.value }))
                }
                className="w-full rounded border px-2.5 py-1.5 font-mono text-[11px] outline-none"
                style={{
                  background: "var(--alba-surface)",
                  borderColor: "var(--alba-border)",
                  color: "var(--alba-text)",
                }}
              />
            </div>
          </div>

          {resultNote && (
            <div
              data-testid="export-result-note"
              className="flex items-start gap-2 rounded-lg border px-3 py-2 text-[11px]"
              style={{
                background: resultIsError
                  ? "rgba(224, 90, 79, 0.14)"
                  : resultIsWarning
                    ? "rgba(226, 180, 120, 0.16)"
                    : "rgba(88, 184, 122, 0.12)",
                borderColor: resultIsError
                  ? "var(--alba-danger)"
                  : resultIsWarning
                    ? "var(--alba-accent)"
                    : "var(--alba-ok)",
                color: "var(--alba-text)",
              }}
            >
              {resultIsError ? (
                <AlertCircle size={14} className="mt-0.5 shrink-0" style={{ color: "var(--alba-danger)" }} />
              ) : resultIsWarning ? (
                <AlertTriangle size={14} className="mt-0.5 shrink-0" style={{ color: "var(--alba-accent)" }} />
              ) : (
                <CheckCircle2 size={14} className="mt-0.5 shrink-0" style={{ color: "var(--alba-ok)" }} />
              )}
              <div className="min-w-0 flex-1">
                <span className="break-all">{resultNote}</span>
                {isNativeRealExport && lastWrittenPath && !resultIsError && (
                  <button
                    type="button"
                    onClick={() => void albaBridge.revealInExplorer(lastWrittenPath)}
                    className="ml-2 inline-flex items-center rounded border px-2 py-0.5 text-[10px] font-medium"
                    style={{
                      borderColor: "var(--alba-ok)",
                      color: "var(--alba-text)",
                    }}
                  >
                    在资源管理器中显示
                  </button>
                )}
              </div>
            </div>
          )}
        </div>

        {/* 底栏动作 */}
        <div
          className="flex items-center justify-between gap-3 border-t px-4 py-3"
          style={{ borderColor: "var(--alba-border)" }}
        >
          <span
            className="min-w-0 flex-1 truncate text-[10px]"
            style={{ color: "var(--alba-subtle)" }}
            title={
              isNativeRealExport
                ? `即将导出至本机（当前版本：${branchLabel}${hasActiveOpticalLab(opticalLab) ? " + 胶片镜头质感" : ""}${aiProgram && Object.keys(aiProgram).length > 0 ? " + 光影重塑" : ""}）`
                : `演示图将通过浏览器下载保存（${sceneWidth}×${sceneHeight}）`
            }
          >
            {isNativeRealExport
              ? `即将导出至本机（当前版本：${branchLabel}${hasActiveOpticalLab(opticalLab) ? " + 胶片镜头质感" : ""}${aiProgram && Object.keys(aiProgram).length > 0 ? " + 光影重塑" : ""}）`
              : `演示图将通过浏览器下载保存（${sceneWidth}×${sceneHeight}）`}
          </span>
          <div className="flex shrink-0 items-center gap-2">
            <GlassButton
              size="sm"
              material="tinted"
              onClick={onClose}
              className="shrink-0 whitespace-nowrap bg-white/85 px-3.5 text-[11px] text-[#57575e] dark:bg-[#32323a] dark:text-[#b4b4bc]"
            >
              取消
            </GlassButton>
            <GlassButton
              size="sm"
              material="tinted"
              data-testid="export-confirm-btn"
              disabled={busy}
              onClick={() => void handleExport()}
              icon={<Download />}
              iconPosition="start"
              className="shrink-0 whitespace-nowrap bg-[#733f07] px-4 text-[12px] text-white disabled:opacity-50 dark:bg-[#e2b478] dark:text-[#18181a]"
            >
              {busy
                ? "正在渲染导出…"
                : isNativeRealExport
                  ? `立即导出 ${fmtMeta.label}`
                  : "下载演示图"}
            </GlassButton>
          </div>
        </div>
      </div>
    </div>
  );
};
