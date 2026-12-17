import React from "react";
import { SegmentedControl, SegmentedControlItem } from "@ui-sdk/react/segmented-control";
import { GlassLens } from "@/components/liquid-glass";

export interface AlbaGlassTabItem<T extends string> {
  value: T;
  label: React.ReactNode;
  icon?: React.ReactNode;
  badge?: number;
  title?: string;
  testId?: string;
  "aria-label"?: string;
  labelClassName?: string;
}

export interface AlbaGlassTabsProps<T extends string> {
  options: readonly AlbaGlassTabItem<T>[];
  value: T;
  onValueChange: (value: T) => void;
  "aria-label": string;
  size?: "xs" | "sm" | "md";
  fullWidth?: boolean;
  highlightClassName?: string;
  className?: string;
  testId?: string;
}

const ITEM_SIZES = {
  xs: "h-6 px-2 text-[11px] gap-1 [&_svg]:size-3",
  sm: "h-7 px-2.5 text-[11px] gap-1.5 [&_svg]:size-3.5",
  md: "h-8 px-3.5 text-[12px] gap-1.5 [&_svg]:size-4",
} as const;

/**
 * Alba 专用光学折射分段导航：
 * 直接复用原版 `GlassLens` WebGL2 流动放大透镜与 `@ui-sdk/react` 无障碍键盘导航，
 * 完整透传 `data-testid`、提示文本与紧凑角标，严格遵循 layout.md 规范。
 */
export function AlbaGlassTabs<T extends string>({
  options,
  value,
  onValueChange,
  size = "sm",
  fullWidth = false,
  highlightClassName = "bg-white dark:bg-[#3a3a42] shadow-xs",
  className = "",
  testId,
  ...aria
}: AlbaGlassTabsProps<T>) {
  return (
    <SegmentedControl<T>
      aria-label={aria["aria-label"]}
      value={value}
      onValueChange={(next) => {
        if (next !== null) onValueChange(next);
      }}
      data-glass-host=""
      data-testid={testId}
      className={`relative isolate ${fullWidth ? "flex w-full" : "inline-flex shrink-0"} items-center gap-0.5 rounded-full border border-black/10 bg-black/[0.06] p-0.5 dark:border-white/10 dark:bg-white/[0.07] ${className}`}
    >
      <GlassLens value={value} />
      {options.map((o) => {
        const selected = o.value === value;
        return (
          <SegmentedControlItem
            key={o.value}
            value={o.value}
            aria-label={o["aria-label"] ?? o.title}
            title={o.title}
            data-testid={o.testId}
            className={`relative inline-flex ${fullWidth ? "min-w-0 flex-1" : "shrink-0"} cursor-pointer items-center justify-center rounded-full font-semibold whitespace-nowrap transition-colors duration-200 outline-none select-none [[data-glass-moving]_&]:transition-none focus-visible:ring-2 focus-visible:ring-[#e2b478] [&_svg]:shrink-0 ${ITEM_SIZES[size]} ${
              selected
                ? "text-[#1c1c1e] dark:text-[#f5f5f7] [[data-glass-traveling]_&]:text-[#57575e] dark:[[data-glass-traveling]_&]:text-[#9898a0]"
                : "text-[#57575e] hover:text-[#1c1c1e] dark:text-[#9898a0] dark:hover:text-[#ececef]"
            }`}
          >
            {selected && (
              <span
                aria-hidden
                data-glass-highlight=""
                className={`absolute inset-0 rounded-full [[data-glass-moving]_&]:opacity-0 ${highlightClassName}`}
              />
            )}
            {o.icon && <span className="relative z-20 flex">{o.icon}</span>}
            {o.label !== undefined && o.label !== null && o.label !== "" && (
              <span className={`relative z-20 ${o.labelClassName ?? ""}`}>{o.label}</span>
            )}
            {typeof o.badge === "number" && o.badge > 0 && (
              <span
                className="relative z-20 rounded-full px-1 font-mono text-[8px] font-bold leading-tight"
                style={{
                  background: "var(--alba-accent)",
                  color: "var(--alba-accent-fg)",
                }}
              >
                {o.badge}
              </span>
            )}
          </SegmentedControlItem>
        );
      })}
    </SegmentedControl>
  );
}
