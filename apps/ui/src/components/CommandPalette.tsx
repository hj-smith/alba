import React, { useEffect, useMemo, useRef, useState } from "react";
import { Command, Search } from "lucide-react";
import { useAccessibleModal } from "../lib/useAccessibleModal";

export interface PaletteCommand {
  id: string;
  label: string;
  category: string;
  shortcut?: string;
  run: () => void;
}

interface CommandPaletteProps {
  open: boolean;
  commands: PaletteCommand[];
  onClose: () => void;
}

export const CommandPalette: React.FC<CommandPaletteProps> = ({
  open,
  commands,
  onClose,
}) => {
  const [query, setQuery] = useState("");
  const [selectedIndex, setSelectedIndex] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const dialogRef = useAccessibleModal<HTMLDivElement>(open, onClose);

  useEffect(() => {
    if (open) {
      setQuery("");
      setSelectedIndex(0);
      setTimeout(() => inputRef.current?.focus(), 10);
    }
  }, [open]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return commands;
    return commands.filter(
      (c) =>
        c.label.toLowerCase().includes(q) ||
        c.category.toLowerCase().includes(q) ||
        (c.shortcut ?? "").toLowerCase().includes(q),
    );
  }, [commands, query]);

  if (!open) return null;

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Escape") {
      onClose();
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      setSelectedIndex((i) => Math.min(filtered.length - 1, i + 1));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setSelectedIndex((i) => Math.max(0, i - 1));
    } else if (e.key === "Enter" && filtered[selectedIndex]) {
      e.preventDefault();
      filtered[selectedIndex].run();
      onClose();
    }
  };

  return (
    <div
      className="alba-modal-backdrop fixed inset-0 z-50 flex items-start justify-center pt-20"
      onClick={onClose}
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-label="快捷命令搜索"
        tabIndex={-1}
        onClick={(e) => e.stopPropagation()}
        onKeyDown={handleKeyDown}
        className="alba-modal-surface w-full max-w-lg overflow-hidden rounded-2xl outline-none"
      >
        <div
          className="flex items-center gap-2 border-b px-3.5 py-2.5"
          style={{ borderColor: "var(--alba-border)" }}
        >
          <Search size={14} style={{ color: "var(--alba-accent)" }} />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setSelectedIndex(0);
            }}
            placeholder="搜索功能、视图切换、色温或 AI 助手… (↑↓ 选择 · Enter 执行)"
            className="flex-1 bg-transparent text-[12px] outline-none"
            style={{ color: "var(--alba-text)" }}
          />
          <span
            className="flex items-center gap-0.5 rounded px-1.5 py-0.5 font-mono text-[10px]"
            style={{ background: "var(--alba-surface)", color: "var(--alba-subtle)" }}
          >
            <Command size={10} />K
          </span>
        </div>

        <div className="max-h-72 overflow-y-auto p-1.5">
          {filtered.length === 0 ? (
            <div className="py-6 text-center text-[11px]" style={{ color: "var(--alba-subtle)" }}>
              未找到匹配命令
            </div>
          ) : (
            filtered.map((cmd, idx) => (
              <button
                key={cmd.id}
                type="button"
                onMouseEnter={() => setSelectedIndex(idx)}
                onClick={() => {
                  cmd.run();
                  onClose();
                }}
                className="flex w-full items-center justify-between rounded-lg px-3 py-2 text-left text-[11px] transition-colors"
                style={{
                  background:
                    idx === selectedIndex ? "var(--alba-accent-soft)" : "transparent",
                  color: idx === selectedIndex ? "var(--alba-accent)" : "var(--alba-text)",
                }}
              >
                <div className="flex items-center gap-2">
                  <span
                    className="rounded px-1.5 py-0.5 text-[9px]"
                    style={{
                      background: "var(--alba-surface)",
                      color: "var(--alba-muted)",
                    }}
                  >
                    {cmd.category}
                  </span>
                  <span className="font-medium">{cmd.label}</span>
                </div>
                {cmd.shortcut && (
                  <kbd
                    className="rounded border px-1.5 py-0.5 font-mono text-[10px]"
                    style={{
                      borderColor: "var(--alba-border-strong)",
                      color: "var(--alba-muted)",
                    }}
                  >
                    {cmd.shortcut}
                  </kbd>
                )}
              </button>
            ))
          )}
        </div>
      </div>
    </div>
  );
};
