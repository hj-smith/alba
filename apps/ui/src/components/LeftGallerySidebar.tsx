import React, { useState } from "react";
import {
  Check,
  Clock,
  Flag,
  FolderOpen,
  FolderPlus,
  ImagePlus,
  RotateCcw,
  Star,
  Trash2,
  XCircle,
} from "lucide-react";
import { DEMO_ALBUM_ID } from "../data/initialData";
import { albaBridge } from "../lib/tauriBridge";
import type { AlbumItem, PhotoAsset, PhotoFlag } from "../types/alba";

interface LeftGallerySidebarProps {
  open: boolean;
  albums: AlbumItem[];
  photos: PhotoAsset[];
  thumbs: Record<string, string>;
  activeAlbumId: string | "all" | "trash";
  activePhotoId: string;
  minRatingFilter: number;
  flagFilter: "all" | "pick" | "reject";
  onSelectAlbum: (albumId: string | "all" | "trash") => void;
  onCreateAlbum: (name: string) => void;
  onTrashAlbum: (albumId: string) => void;
  onRestoreAlbum: (albumId: string) => void;
  onSelectPhoto: (photoId: string) => void;
  onRatePhoto: (photoId: string, rating: number) => void;
  onFlagPhoto: (photoId: string, flag: PhotoFlag) => void;
  onTrashPhoto: (photoId: string) => void;
  onRestorePhoto: (photoId: string) => void;
  onMinRatingChange: (r: number) => void;
  onFlagFilterChange: (f: "all" | "pick" | "reject") => void;
  onImportLocalImage: (file: File) => void;
  onScanRawFolder?: (folderPath: string) => void;
  onOpenRawPaths?: (paths: string[]) => void;
  recentFolders?: string[];
  previewFailedIds?: Record<string, boolean>;
  onRetryPreview?: (photoId: string, filePath?: string) => void;
}

export const LeftGallerySidebar: React.FC<LeftGallerySidebarProps> = ({
  open,
  albums,
  photos,
  thumbs,
  activeAlbumId,
  activePhotoId,
  minRatingFilter,
  flagFilter,
  onSelectAlbum,
  onCreateAlbum,
  onTrashAlbum,
  onRestoreAlbum,
  onSelectPhoto,
  onRatePhoto,
  onFlagPhoto,
  onTrashPhoto,
  onRestorePhoto,
  onMinRatingChange,
  onFlagFilterChange,
  onImportLocalImage,
  onScanRawFolder,
  onOpenRawPaths,
  recentFolders = [],
  previewFailedIds = {},
  onRetryPreview,
}) => {
  const [newAlbumName, setNewAlbumName] = useState("");
  const [rawFolderPath, setRawFolderPath] = useState("");
  const [showFolderInput, setShowFolderInput] = useState(false);
  if (!open) return null;

  const activeAlbums = albums.filter((a) => !a.trashedAt);
  const trashedAlbums = albums.filter((a) => a.trashedAt);
  const trashedPhotos = photos.filter((p) => p.trashedAt);
  const realPhotos = photos.filter((p) => !p.trashedAt && !p.isDemoSample);

  const visiblePhotos =
    activeAlbumId === "trash"
      ? trashedPhotos
      : photos.filter((p) => {
          if (p.trashedAt) return false;
          if (activeAlbumId === "all") {
            // 「全部照片」仅显示用户真实照片，绝不混入演示样片
            if (p.isDemoSample) return false;
          } else if (p.albumId !== activeAlbumId) {
            return false;
          }
          if (p.rating < minRatingFilter) return false;
          if (flagFilter !== "all" && p.flag !== flagFilter) return false;
          return true;
        });

  const handleAddAlbum = (e: React.FormEvent) => {
    e.preventDefault();
    const label = newAlbumName.trim() || "新建相册";
    onCreateAlbum(label);
    setNewAlbumName("");
  };

  return (
    <aside
      className="alba-plain-panel flex h-full w-[244px] shrink-0 flex-col overflow-hidden rounded-2xl"
    >
      {/* 相册区（支持重名相册与软删进回收站） */}
      <div className="border-b p-2.5" style={{ borderColor: "var(--alba-border)" }}>
        <div className="mb-1.5 flex items-center justify-between text-[11px]">
          <span className="font-semibold">相册与目录</span>
          <div className="flex items-center gap-1">
            {onScanRawFolder && (
              <button
                type="button"
                onClick={async () => {
                  if (albaBridge.isDesktop()) {
                    try {
                      const picked = await albaBridge.pickRawFolder();
                      if (picked) {
                        onScanRawFolder(picked);
                        return;
                      }
                    } catch {
                      // 降级为手动输入路径（支持 NAS UNC 路径）
                    }
                  }
                  setShowFolderInput((v) => !v);
                }}
                onContextMenu={(e) => {
                  e.preventDefault();
                  setShowFolderInput((v) => !v);
                }}
                className="flex cursor-pointer items-center gap-1 rounded px-1.5 py-0.5 text-[10px]"
                style={{
                  background: "var(--alba-surface)",
                  color: "var(--alba-text)",
                }}
                title="选择本地照片文件夹（右键可手动输入网络共享路径）"
              >
                <FolderOpen size={11} />
                打开目录
              </button>
            )}
            {albaBridge.isDesktop() && onOpenRawPaths ? (
              <button
                type="button"
                onClick={async () => {
                  try {
                    const files = await albaBridge.pickRawFiles();
                    if (files.length > 0) onOpenRawPaths(files);
                  } catch {
                    // 用户取消
                  }
                }}
                className="flex cursor-pointer items-center gap-1 rounded px-1.5 py-0.5 text-[10px]"
                style={{
                  background: "var(--alba-accent-soft)",
                  color: "var(--alba-accent)",
                }}
                title="选择 NEF / DNG / ARW / CR3 等相机原片"
              >
                <ImagePlus size={11} />
                打开原片
              </button>
            ) : (
              <label
                className="flex cursor-pointer items-center gap-1 rounded px-1.5 py-0.5 text-[10px]"
                style={{
                  background: "var(--alba-accent-soft)",
                  color: "var(--alba-accent)",
                }}
                title="导入本机图片开始预览编辑"
              >
                <ImagePlus size={11} />
                导入图片
                <input
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file) onImportLocalImage(file);
                    e.currentTarget.value = "";
                  }}
                />
              </label>
            )}
          </div>
        </div>
        {showFolderInput && onScanRawFolder && (
          <form
            onSubmit={(e) => {
              e.preventDefault();
              if (rawFolderPath.trim()) {
                onScanRawFolder(rawFolderPath.trim());
                setShowFolderInput(false);
              }
            }}
            className="mb-2 flex items-center gap-1"
          >
            <input
              type="text"
              value={rawFolderPath}
              onChange={(e) => setRawFolderPath(e.target.value)}
              placeholder="输入本地或网络文件夹路径…"
              className="min-w-0 flex-1 rounded border px-2 py-1 font-mono text-[10px] outline-none"
              style={{
                background: "var(--alba-surface)",
                borderColor: "var(--alba-border)",
                color: "var(--alba-text)",
              }}
            />
            <button
              type="submit"
              className="rounded px-2 py-1 text-[10px] font-medium"
              style={{
                background: "var(--alba-accent)",
                color: "var(--alba-accent-fg)",
              }}
            >
              扫描
            </button>
          </form>
        )}

        <div className="space-y-0.5 text-[11px]">
          <button
            type="button"
            onClick={() => onSelectAlbum("all")}
            className="flex w-full items-center justify-between rounded px-2 py-1 text-left transition-colors"
            style={{
              background: activeAlbumId === "all" ? "var(--alba-accent-soft)" : "transparent",
              color: activeAlbumId === "all" ? "var(--alba-accent)" : "var(--alba-text)",
            }}
          >
            <span>全部照片</span>
            <span className="tabular-nums text-[10px]" style={{ color: "var(--alba-subtle)" }}>
              {realPhotos.length}
            </span>
          </button>

          {activeAlbums.map((alb) => {
            const count = photos.filter((p) => !p.trashedAt && p.albumId === alb.id).length;
            const selected = activeAlbumId === alb.id;
            return (
              <div
                key={alb.id}
                className="group flex items-center justify-between rounded px-2 py-1"
                style={{
                  background: selected ? "var(--alba-accent-soft)" : "transparent",
                }}
              >
                <button
                  type="button"
                  onClick={() => onSelectAlbum(alb.id)}
                  className="flex min-w-0 flex-1 items-center justify-between text-left"
                  style={{ color: selected ? "var(--alba-accent)" : "var(--alba-text)" }}
                >
                  <span className="truncate">{alb.name}</span>
                  <span className="tabular-nums text-[10px]" style={{ color: "var(--alba-subtle)" }}>
                    {count}
                  </span>
                </button>
                <button
                  type="button"
                  onClick={() => onTrashAlbum(alb.id)}
                  title="移入回收站（可随时恢复）"
                  className="ml-1 opacity-0 transition-opacity group-hover:opacity-100"
                  style={{ color: "var(--alba-muted)" }}
                >
                  <Trash2 size={11} />
                </button>
              </div>
            );
          })}

          <button
            type="button"
            onClick={() => onSelectAlbum("trash")}
            className="flex w-full items-center justify-between rounded px-2 py-1 text-left transition-colors"
            style={{
              background: activeAlbumId === "trash" ? "var(--alba-accent-soft)" : "transparent",
              color: activeAlbumId === "trash" ? "var(--alba-accent)" : "var(--alba-muted)",
            }}
          >
            <span className="flex items-center gap-1.5">
              <Trash2 size={11} />
              回收站
            </span>
            <span className="tabular-nums text-[10px]">
              {trashedPhotos.length + trashedAlbums.length}
            </span>
          </button>
        </div>

        {/* 最近打开的真实目录（重启后不丢失） */}
        {recentFolders.length > 0 && onScanRawFolder && (
          <div className="mt-2 border-t pt-1.5" style={{ borderColor: "var(--alba-border)" }}>
            <div className="mb-1 flex items-center gap-1 text-[9px]" style={{ color: "var(--alba-subtle)" }}>
              <Clock size={9} />
              最近目录
            </div>
            <div className="space-y-0.5">
              {recentFolders.slice(0, 4).map((folder) => {
                const shortName = folder.split(/[\\/]/).filter(Boolean).pop() ?? folder;
                return (
                  <button
                    key={folder}
                    type="button"
                    onClick={() => onScanRawFolder(folder)}
                    title={folder}
                    className="flex w-full items-center justify-between gap-1 rounded px-1.5 py-0.5 text-left text-[10px] hover:opacity-90"
                    style={{ background: "var(--alba-surface)", color: "var(--alba-muted)" }}
                  >
                    <span className="truncate font-mono">{shortName}</span>
                    <FolderOpen size={9} className="shrink-0" style={{ color: "var(--alba-accent)" }} />
                  </button>
                );
              })}
            </div>
          </div>
        )}

        {/* 新建相册（明确支持重名） */}
        <form onSubmit={handleAddAlbum} className="mt-2 flex items-center gap-1">
          <input
            type="text"
            value={newAlbumName}
            onChange={(e) => setNewAlbumName(e.target.value)}
            placeholder="新建相册（允许重名）…"
            className="min-w-0 flex-1 rounded border px-2 py-1 text-[10px] outline-none"
            style={{
              background: "var(--alba-surface)",
              borderColor: "var(--alba-border)",
              color: "var(--alba-text)",
            }}
          />
          <button
            type="submit"
            className="rounded border p-1"
            style={{
              borderColor: "var(--alba-border-strong)",
              color: "var(--alba-accent)",
            }}
            title="新建相册"
          >
            <FolderPlus size={12} />
          </button>
        </form>
      </div>

      {/* 星标 / 旗标筛选条 */}
      {activeAlbumId !== "trash" && (
        <div
          className="flex items-center justify-between border-b px-2.5 py-1.5 text-[10px]"
          style={{ borderColor: "var(--alba-border)" }}
        >
          <div className="flex items-center gap-1">
            {(["all", "pick", "reject"] as const).map((f) => (
              <button
                key={f}
                type="button"
                onClick={() => onFlagFilterChange(f)}
                className="rounded px-1.5 py-0.5"
                style={{
                  background: flagFilter === f ? "var(--alba-accent-soft)" : "transparent",
                  color: flagFilter === f ? "var(--alba-accent)" : "var(--alba-muted)",
                }}
              >
                {f === "all" ? "全部" : f === "pick" ? "留用 P" : "淘汰 X"}
              </button>
            ))}
          </div>
          <button
            type="button"
            onClick={() => onMinRatingChange(minRatingFilter >= 4 ? 0 : minRatingFilter + 1)}
            className="flex items-center gap-0.5 rounded px-1.5 py-0.5 tabular-nums"
            style={{
              background: minRatingFilter > 0 ? "var(--alba-accent-soft)" : "transparent",
              color: minRatingFilter > 0 ? "var(--alba-accent)" : "var(--alba-muted)",
            }}
            title="点击循环筛选最低星级"
          >
            <Star size={10} fill={minRatingFilter > 0 ? "currentColor" : "none"} />≥{minRatingFilter}
          </button>
        </div>
      )}

      {/* 胶片带 / 回收站列表 */}
      <div className="flex-1 space-y-2 overflow-y-auto p-2.5">
        {activeAlbumId === "trash" && trashedAlbums.length > 0 && (
          <div className="space-y-1">
            <div className="text-[10px]" style={{ color: "var(--alba-subtle)" }}>
              已删除相册
            </div>
            {trashedAlbums.map((alb) => (
              <div
                key={alb.id}
                className="flex items-center justify-between rounded border px-2 py-1 text-[11px]"
                style={{
                  background: "var(--alba-surface)",
                  borderColor: "var(--alba-border)",
                }}
              >
                <span className="truncate">{alb.name}</span>
                <button
                  type="button"
                  onClick={() => onRestoreAlbum(alb.id)}
                  className="flex items-center gap-1 text-[10px]"
                  style={{ color: "var(--alba-accent)" }}
                >
                  <RotateCcw size={10} />
                  恢复
                </button>
              </div>
            ))}
          </div>
        )}

        {visiblePhotos.length === 0 ? (
          <div className="space-y-2 py-8 text-center text-[11px]" style={{ color: "var(--alba-subtle)" }}>
            <div>
              {activeAlbumId === "trash"
                ? "回收站中没有照片"
                : activeAlbumId === "all" && realPhotos.length === 0
                  ? "尚未打开本机照片"
                  : "当前筛选条件下暂无照片"}
            </div>
            {activeAlbumId === "all" && realPhotos.length === 0 && (
              <button
                type="button"
                onClick={() => onSelectAlbum(DEMO_ALBUM_ID)}
                className="rounded-md border px-2.5 py-1 text-[10px] font-medium"
                style={{ borderColor: "var(--alba-border-strong)", color: "var(--alba-accent)" }}
              >
                查看示例样片（演示）
              </button>
            )}
          </div>
        ) : (
          visiblePhotos.map((photo) => {
            const isSelected = photo.id === activePhotoId;
            return (
              <div
                key={photo.id}
                onClick={() => onSelectPhoto(photo.id)}
                className="group cursor-pointer overflow-hidden rounded-lg border transition-all"
                style={{
                  background: "var(--alba-surface)",
                  borderColor: isSelected ? "var(--alba-accent)" : "var(--alba-border)",
                }}
              >
                <div className="relative aspect-[3/2] w-full overflow-hidden bg-black/30">
                  {thumbs[photo.id] ? (
                    <img
                      src={thumbs[photo.id]}
                      alt={photo.filename}
                      className="h-full w-full object-cover"
                    />
                  ) : previewFailedIds[photo.id] ? (
                    <div
                      className="flex h-full w-full flex-col items-center justify-center gap-1.5 text-[10px]"
                      style={{
                        background: "linear-gradient(135deg, #1d1d21 0%, #26262c 100%)",
                        color: "var(--alba-muted)",
                      }}
                    >
                      <span>预览加载失败</span>
                      {onRetryPreview && (
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            onRetryPreview(photo.id, photo.filePath);
                          }}
                          className="rounded px-2 py-0.5 text-[10px] font-medium"
                          style={{
                            background: "var(--alba-accent-soft)",
                            color: "var(--alba-accent)",
                          }}
                        >
                          重试加载
                        </button>
                      )}
                    </div>
                  ) : (
                    <div
                      className="flex h-full w-full flex-col items-center justify-center gap-1 text-[10px]"
                      style={{
                        background: "linear-gradient(135deg, #1d1d21 0%, #26262c 100%)",
                        color: "var(--alba-subtle)",
                      }}
                    >
                      <span className="h-3 w-3 animate-pulse rounded-full" style={{ background: "var(--alba-accent-soft)" }} />
                      <span>加载预览…</span>
                    </div>
                  )}
                  <span
                    className="absolute top-1.5 left-1.5 rounded px-1.5 py-0.5 font-mono text-[9px] font-semibold"
                    style={{
                      background: photo.isDemoSample
                        ? "rgba(115, 63, 7, 0.88)"
                        : "rgba(18,18,20,0.78)",
                      color: "#ececef",
                    }}
                  >
                    {photo.isDemoSample ? "演示样片" : `${photo.format} · ${photo.megapixels}`}
                  </span>
                  {photo.flag !== "none" && (
                    <span
                      className="absolute top-1.5 right-1.5 rounded-full p-1"
                      style={{
                        background:
                          photo.flag === "pick"
                            ? "rgba(88,184,122,0.88)"
                            : "rgba(224,90,79,0.88)",
                        color: "#fff",
                      }}
                    >
                      {photo.flag === "pick" ? <Check size={9} /> : <XCircle size={9} />}
                    </span>
                  )}
                  {!photo.isDemoSample && typeof photo.cullScore === "number" && photo.cullScore >= 0.7 && (
                    <span
                      data-testid={`sidebar-ai-cull-badge-${photo.id}`}
                      className="absolute right-1.5 bottom-1.5 inline-flex items-center gap-1 rounded-full px-1.5 py-0.5 font-mono text-[8.5px] font-medium"
                      style={{
                        background: "rgba(18, 18, 22, 0.8)",
                        color: "#d8dce6",
                        border: "1px solid rgba(255, 255, 255, 0.14)",
                      }}
                      title={`AI 自动初筛画质与构图综合评分：${Math.round(photo.cullScore * 100)} 分（独立于用户/相机星级）`}
                    >
                      <span className="h-1.5 w-1.5 rounded-full" style={{ background: "#5fa8d3" }} />
                      精选 {Math.round(photo.cullScore * 100)} 分
                    </span>
                  )}
                </div>

                <div className="space-y-1 p-2">
                  <div className="flex items-center justify-between gap-1">
                    <span className="truncate font-mono text-[11px] font-medium">
                      {photo.filename}
                    </span>
                    {photo.trashedAt ? (
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          onRestorePhoto(photo.id);
                        }}
                        className="flex items-center gap-0.5 text-[10px]"
                        style={{ color: "var(--alba-accent)" }}
                      >
                        <RotateCcw size={10} />
                        恢复
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          onTrashPhoto(photo.id);
                        }}
                        title="移入回收站"
                        className="opacity-0 transition-opacity group-hover:opacity-100"
                        style={{ color: "var(--alba-muted)" }}
                      >
                        <Trash2 size={11} />
                      </button>
                    )}
                  </div>

                  {/* 星标 & 旗标快捷点选 */}
                  {!photo.trashedAt && (
                    <div className="flex items-center justify-between">
                      <div
                        className="flex items-center gap-0.5"
                        data-testid={`sidebar-rating-${photo.id}`}
                        data-rating={photo.rating}
                      >
                        {[1, 2, 3, 4, 5].map((star) => (
                          <button
                            key={star}
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              onRatePhoto(photo.id, photo.rating === star ? 0 : star);
                            }}
                            style={{
                              color:
                                star <= photo.rating
                                  ? "var(--alba-accent)"
                                  : "var(--alba-subtle)",
                            }}
                          >
                            <Star
                              size={10}
                              fill={star <= photo.rating ? "currentColor" : "none"}
                            />
                          </button>
                        ))}
                      </div>
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          const next: PhotoFlag =
                            photo.flag === "none"
                              ? "pick"
                              : photo.flag === "pick"
                                ? "reject"
                                : "none";
                          onFlagPhoto(photo.id, next);
                        }}
                        className="flex items-center gap-0.5 text-[10px]"
                        style={{ color: "var(--alba-muted)" }}
                        title="切换旗标（留用/淘汰/无）"
                      >
                        <Flag size={10} />
                        {photo.flag === "pick"
                          ? "留用"
                          : photo.flag === "reject"
                            ? "淘汰"
                            : "旗标"}
                      </button>
                    </div>
                  )}
                </div>
              </div>
            );
          })
        )}
      </div>
    </aside>
  );
};
