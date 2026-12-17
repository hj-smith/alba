import React, { useState } from "react";
import { RotateCcw } from "lucide-react";
import {
  DEFAULT_HSL,
  DEFAULT_HSL_CHANNEL,
  HSL_COLOR_ORDER,
  type HslChannelValue,
  type HslColorId,
  type HslConfig,
} from "../types/alba";
import { DevelopSlider } from "./DevelopSlider";

interface HslMixerPanelProps {
  hsl: HslConfig;
  onChange: (next: HslConfig) => void;
}

const HSL_SWATCHES: Record<
  HslColorId,
  {
    label: string;
    hex: string;
    hueGrad: string;
    satGrad: string;
    lumGrad: string;
  }
> = {
  red: {
    label: "红",
    hex: "#e34a46",
    hueGrad: "linear-gradient(90deg, #d84b9e 0%, #e34a46 50%, #e8883c 100%)",
    satGrad: "linear-gradient(90deg, #68686e 0%, #e34a46 100%)",
    lumGrad: "linear-gradient(90deg, #2e1212 0%, #e34a46 55%, #ffd2d0 100%)",
  },
  orange: {
    label: "橙",
    hex: "#e8883c",
    hueGrad: "linear-gradient(90deg, #e34a46 0%, #e8883c 50%, #e6cb45 100%)",
    satGrad: "linear-gradient(90deg, #68686e 0%, #e8883c 100%)",
    lumGrad: "linear-gradient(90deg, #331e0d 0%, #e8883c 55%, #ffe6cf 100%)",
  },
  yellow: {
    label: "黄",
    hex: "#e4c943",
    hueGrad: "linear-gradient(90deg, #e8883c 0%, #e4c943 50%, #6ac458 100%)",
    satGrad: "linear-gradient(90deg, #68686e 0%, #e4c943 100%)",
    lumGrad: "linear-gradient(90deg, #332e10 0%, #e4c943 55%, #fff8c9 100%)",
  },
  green: {
    label: "绿",
    hex: "#52bd68",
    hueGrad: "linear-gradient(90deg, #c2d445 0%, #52bd68 50%, #3cbcb8 100%)",
    satGrad: "linear-gradient(90deg, #68686e 0%, #52bd68 100%)",
    lumGrad: "linear-gradient(90deg, #102e17 0%, #52bd68 55%, #d2f8da 100%)",
  },
  aqua: {
    label: "青",
    hex: "#3bbab8",
    hueGrad: "linear-gradient(90deg, #52bd68 0%, #3bbab8 50%, #4b8be8 100%)",
    satGrad: "linear-gradient(90deg, #68686e 0%, #3bbab8 100%)",
    lumGrad: "linear-gradient(90deg, #0d2b2b 0%, #3bbab8 55%, #cff7f6 100%)",
  },
  blue: {
    label: "蓝",
    hex: "#4a86e8",
    hueGrad: "linear-gradient(90deg, #3bbab8 0%, #4a86e8 50%, #8e5ee6 100%)",
    satGrad: "linear-gradient(90deg, #68686e 0%, #4a86e8 100%)",
    lumGrad: "linear-gradient(90deg, #101f3a 0%, #4a86e8 55%, #d2e4ff 100%)",
  },
  purple: {
    label: "紫",
    hex: "#9360e6",
    hueGrad: "linear-gradient(90deg, #4a86e8 0%, #9360e6 50%, #d84ca8 100%)",
    satGrad: "linear-gradient(90deg, #68686e 0%, #9360e6 100%)",
    lumGrad: "linear-gradient(90deg, #211238 0%, #9360e6 55%, #e6d7ff 100%)",
  },
  magenta: {
    label: "品红",
    hex: "#da52a8",
    hueGrad: "linear-gradient(90deg, #9360e6 0%, #da52a8 50%, #e34a46 100%)",
    satGrad: "linear-gradient(90deg, #68686e 0%, #da52a8 100%)",
    lumGrad: "linear-gradient(90deg, #351028 0%, #da52a8 55%, #ffd6f0 100%)",
  },
};

export const HslMixerPanel: React.FC<HslMixerPanelProps> = ({ hsl, onChange }) => {
  const [activeColor, setActiveColor] = useState<HslColorId>("blue");
  const current = hsl[activeColor];
  const swatch = HSL_SWATCHES[activeColor];

  const patchChannel = (patch: Partial<HslChannelValue>) => {
    onChange({
      ...hsl,
      [activeColor]: {
        ...current,
        ...patch,
      },
    });
  };

  const resetActiveColor = () => {
    onChange({
      ...hsl,
      [activeColor]: { ...DEFAULT_HSL_CHANNEL },
    });
  };

  const resetAllColors = () => {
    onChange({
      red: { ...DEFAULT_HSL.red },
      orange: { ...DEFAULT_HSL.orange },
      yellow: { ...DEFAULT_HSL.yellow },
      green: { ...DEFAULT_HSL.green },
      aqua: { ...DEFAULT_HSL.aqua },
      blue: { ...DEFAULT_HSL.blue },
      purple: { ...DEFAULT_HSL.purple },
      magenta: { ...DEFAULT_HSL.magenta },
    });
  };

  return (
    <div className="space-y-2" data-testid="hsl-mixer-panel">
      {/* 8 色药丸选择器 */}
      <div className="grid grid-cols-8 gap-1">
        {HSL_COLOR_ORDER.map((id) => {
          const s = HSL_SWATCHES[id];
          const ch = hsl[id];
          const modified =
            Math.abs(ch.hue) > 0.1 || Math.abs(ch.sat) > 0.1 || Math.abs(ch.lum) > 0.1;
          const active = activeColor === id;
          return (
            <button
              key={id}
              type="button"
              data-testid={`hsl-pill-${id}`}
              onClick={() => setActiveColor(id)}
              title={`${s.label}色（色相:${ch.hue} 饱和:${ch.sat} 明度:${ch.lum}）`}
              className="relative flex flex-col items-center gap-0.5 rounded-md border py-1 transition-all"
              style={{
                background: active ? "var(--alba-surface-hover)" : "var(--alba-surface)",
                borderColor: active ? s.hex : "var(--alba-border)",
              }}
            >
              <span
                className="h-3 w-3 rounded-full"
                style={{
                  background: s.hex,
                  boxShadow: active ? `0 0 0 2px rgba(255,255,255,0.22)` : "none",
                }}
              />
              <span
                className="text-[9px] leading-none"
                style={{ color: active ? "var(--alba-text)" : "var(--alba-muted)" }}
              >
                {s.label}
              </span>
              {modified && (
                <span
                  className="absolute top-0.5 right-0.5 h-1.5 w-1.5 rounded-full"
                  style={{ background: "var(--alba-accent)" }}
                />
              )}
            </button>
          );
        })}
      </div>

      {/* 当前色段 3 根高精度滑块 */}
      <div
        className="rounded-lg border px-2.5 py-2"
        style={{
          background: "var(--alba-surface)",
          borderColor: "var(--alba-border)",
        }}
      >
        <div className="mb-1 flex items-center justify-between text-[10px]">
          <span className="flex items-center gap-1.5 font-medium">
            <span
              className="inline-block h-2 w-2 rounded-full"
              style={{ background: swatch.hex }}
            />
            {swatch.label}色调整
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={resetActiveColor}
              className="text-[10px] hover:opacity-80"
              style={{ color: "var(--alba-muted)" }}
            >
              重置{swatch.label}
            </button>
            <button
              type="button"
              onClick={resetAllColors}
              className="flex items-center gap-0.5 text-[10px] hover:opacity-80"
              style={{ color: "var(--alba-subtle)" }}
            >
              <RotateCcw size={9} />
              全部重置
            </button>
          </div>
        </div>

        <DevelopSlider
          label="色相"
          value={current.hue}
          min={-100}
          max={100}
          step={1}
          trackGradient={swatch.hueGrad}
          onChange={(v) => patchChannel({ hue: v })}
        />
        <DevelopSlider
          label="饱和度"
          value={current.sat}
          min={-100}
          max={100}
          step={1}
          trackGradient={swatch.satGrad}
          onChange={(v) => patchChannel({ sat: v })}
        />
        <DevelopSlider
          label="明度"
          value={current.lum}
          min={-100}
          max={100}
          step={1}
          trackGradient={swatch.lumGrad}
          onChange={(v) => patchChannel({ lum: v })}
        />
      </div>
    </div>
  );
};
