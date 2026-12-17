import React from "react";
import { ChevronDown, ChevronRight, RotateCcw } from "lucide-react";

interface AccordionSectionProps {
  title: string;
  badge?: string;
  modified?: boolean;
  open: boolean;
  testId?: string;
  onToggle: () => void;
  onReset?: () => void;
  children: React.ReactNode;
}

export const AccordionSection: React.FC<AccordionSectionProps> = ({
  title,
  badge,
  modified = false,
  open,
  testId,
  onToggle,
  onReset,
  children,
}) => {
  return (
    <section
      className="border-t pt-2"
      style={{ borderColor: "var(--alba-border)" }}
      data-testid={testId}
    >
      <div className="mb-1.5 flex items-center justify-between gap-1">
        <button
          type="button"
          data-testid={testId ? `${testId}-toggle` : undefined}
          onClick={onToggle}
          className="flex min-w-0 flex-1 items-center gap-1 text-left text-[10px] font-semibold tracking-wider uppercase transition-colors hover:opacity-90"
          style={{ color: open ? "var(--alba-text)" : "var(--alba-muted)" }}
        >
          {open ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
          <span className="truncate">{title}</span>
          {modified && (
            <span
              className="h-1.5 w-1.5 shrink-0 rounded-full"
              style={{ background: "var(--alba-accent)" }}
              title="本模块已调整"
            />
          )}
          {badge && (
            <span
              className="ml-auto rounded px-1 py-0 text-[9px] font-normal normal-case"
              style={{
                background: "var(--alba-surface)",
                color: "var(--alba-subtle)",
              }}
            >
              {badge}
            </span>
          )}
        </button>

        {onReset && modified && (
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              onReset();
            }}
            title={`重置「${title}」`}
            className="rounded p-0.5 hover:opacity-80"
            style={{ color: "var(--alba-subtle)" }}
          >
            <RotateCcw size={10} />
          </button>
        )}
      </div>

      {open && <div className="pb-1">{children}</div>}
    </section>
  );
};
