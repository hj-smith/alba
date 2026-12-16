import React, { useState } from "react";
import {
  Check,
  Flag,
  FolderPlus,
  ImagePlus,
  RotateCcw,
  Star,
  Trash2,
  XCircle,
} from "lucide-react";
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
}) => {
  const [newAlbumName, setNewAlbumName] = useState("");
  if (!open) return null;

  const activeAlbums = albums.filter((a) => !a.trashedAt);
  const trashedAlbums = albums.filter((a) => a.trashedAt);
  const trashedPhotos = photos.filter((p) => p.trashedAt);

  const visiblePhotos =
    activeAlbumId === "trash"
      ? trashedPhotos
      : photos.filter((p) => {
          if (p.trashedAt) return false;
          if (activeAlbumId !== "all" && p.albumId !== activeAlbumId) return false;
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
      className="flex h-full w-[244px] shrink-0 flex-col border-r"
      style={{
        background: "var(--alba-panel)",
        borderColor: "var(--alba-border)",
      }}
    >
      {/* 相册区（支持重名相册与软删进回收站） */}
      <div className="border-b p-2.5" style={{ borderColor: "var(--alba-border)" }}>
        <div className="mb-1.5 flex items-center justify-between text-[11px]">
          <span className="font-semibold">档案与相册</span>
          <label
            className="flex cursor-pointer items-center gap-1 rounded px-1.5 py-0.5 text-[10px]"
            style={{
              background: "var(--alba-accent-soft)",
              color: "var(--alba-accent)",
            }}
            title="导入本机图片测试 GPU 画布"
          >
            <ImagePlus size={11} />
            导入本机图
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
        </div>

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
              {photos.filter((p) => !p.trashedAt).length}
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
              回收站（软删除）
            </span>
            <span className="tabular-nums text-[10px]">
              {trashedPhotos.length + trashedAlbums.length}
            </span>
          </button>
        </div>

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
          <div className="py-8 text-center text-[11px]" style={{ color: "var(--alba-subtle)" }}>
            {activeAlbumId === "trash" ? "回收站中没有照片" : "当前筛选条件下暂无照片"}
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
                  {thumbs[photo.id] && (
                    <img
                      src={thumbs[photo.id]}
                      alt={photo.filename}
                      className="h-full w-full object-cover"
                    />
                  )}
                  <span
                    className="absolute top-1.5 left-1.5 rounded px-1.5 py-0.5 font-mono text-[9px] font-semibold"
                    style={{ background: "rgba(18,18,20,0.78)", color: "#ececef" }}
                  >
                    {photo.format} · {photo.megapixels}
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
                        title="软删至回收站"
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
                      <div className="flex items-center gap-0.5">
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
