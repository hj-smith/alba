import React, { useEffect, useRef, useState } from "react";
import { WebGpuCanvasEngine } from "../canvas/WebGpuCanvas";
import type { GeneratedScene } from "../canvas/syntheticAssets";
import type {
  CanvasTelemetry,
  DevelopRecipe,
  LoupeState,
  ViewportTransform,
} from "../types/alba";

interface GpuViewportProps {
  scene: GeneratedScene;
  recipe: DevelopRecipe;
  viewport: ViewportTransform;
  loupe: LoupeState;
  showOriginal: boolean;
  showClipping: boolean;
  splitCurtainX?: number;
  label?: string;
  sublabel?: string;
  active?: boolean;
  onViewportChange: (next: ViewportTransform) => void;
  onLoupeMove: (uvX: number, uvY: number) => void;
  onTelemetry?: (t: CanvasTelemetry) => void;
  onSelect?: () => void;
  onSplitCurtainChange?: (x: number) => void;
}

export const GpuViewport: React.FC<GpuViewportProps> = ({
  scene,
  recipe,
  viewport,
  loupe,
  showOriginal,
  showClipping,
  splitCurtainX = -1,
  label,
  sublabel,
  active = false,
  onViewportChange,
  onLoupeMove,
  onTelemetry,
  onSelect,
  onSplitCurtainChange,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const engineRef = useRef<WebGpuCanvasEngine | null>(null);
  const latestParamsRef = useRef({
    recipe,
    viewport,
    loupe,
    showOriginal,
    showClipping,
    splitCurtainX,
  });
  latestParamsRef.current = {
    recipe,
    viewport,
    loupe,
    showOriginal,
    showClipping,
    splitCurtainX,
  };

  const [ready, setReady] = useState(false);
  const dragPanRef = useRef<{
    mode: "pan" | "curtain";
    startX: number;
    startY: number;
    startPanX: number;
    startPanY: number;
  } | null>(null);

  // 初始化 WebGPU（自动降级 WebGL2/Canvas2D）
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    let cancelled = false;
    const engine = new WebGpuCanvasEngine(canvas);
    engineRef.current = engine;

    engine
      .init()
      .then(() => {
        if (cancelled) {
          engine.dispose();
          return;
        }
        engine.uploadScene(scene);
        const rect = containerRef.current?.getBoundingClientRect();
        if (rect) {
          engine.resize(rect.width, rect.height, window.devicePixelRatio || 1);
        }
        engine.render(latestParamsRef.current);
        setReady(true);
        const liveTelemetry = engine.getTelemetry();
        onTelemetry?.(liveTelemetry);
        // 暴露给自动化压测/探针读取
        (window as unknown as Record<string, unknown>).__ALBA_TELEMETRY__ = liveTelemetry;
      })
      .catch((err) => {
        console.error("Alba GPU canvas init failed:", err);
      });

    return () => {
      cancelled = true;
      engine.dispose();
      engineRef.current = null;
    };
    // 仅挂载时初始化 GPU 上下文一次
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // 切换照片时重新上传纹理（仅切图时上传一次，滑块拖动零纹理上传）
  useEffect(() => {
    if (!ready || !engineRef.current) return;
    engineRef.current.uploadScene(scene);
    engineRef.current.render(latestParamsRef.current);
    onTelemetry?.(engineRef.current.getTelemetry());
  }, [ready, scene, onTelemetry]);

  // 尺寸变化同步（多 DPI 无闪烁）
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    const ro = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry || !engineRef.current) return;
      const { width, height } = entry.contentRect;
      engineRef.current.resize(width, height, window.devicePixelRatio || 1);
      engineRef.current.render(latestParamsRef.current);
    });
    ro.observe(container);
    return () => ro.disconnect();
  }, []);

  // 参数/视口/放大镜变化 → 仅写入 112 字节 Uniform 重绘（零拷贝）
  useEffect(() => {
    if (!ready || !engineRef.current) return;
    const rafId = requestAnimationFrame(() => {
      if (!engineRef.current) return;
      engineRef.current.render(latestParamsRef.current);
      const t = engineRef.current.getTelemetry();
      onTelemetry?.(t);
      (window as unknown as Record<string, unknown>).__ALBA_TELEMETRY__ = t;
    });
    return () => cancelAnimationFrame(rafId);
  }, [
    ready,
    recipe,
    viewport,
    loupe,
    showOriginal,
    showClipping,
    splitCurtainX,
    onTelemetry,
  ]);

  const handleWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
    const nextZoom = Math.max(0.4, Math.min(8.0, viewport.zoom * factor));
    onViewportChange({
      ...viewport,
      zoom: Number(nextZoom.toFixed(3)),
    });
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    onSelect?.();
    if (e.button !== 0) return;
    const rect = containerRef.current?.getBoundingClientRect();
    if (!rect) return;

    const uvX = (e.clientX - rect.left) / rect.width;
    const hitCurtain =
      splitCurtainX >= 0 && Math.abs(uvX - splitCurtainX) * rect.width < 12;

    e.currentTarget.setPointerCapture(e.pointerId);
    dragPanRef.current = {
      mode: hitCurtain ? "curtain" : "pan",
      startX: e.clientX,
      startY: e.clientY,
      startPanX: viewport.panX,
      startPanY: viewport.panY,
    };
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const rect = containerRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0 || rect.height <= 0) return;
    const uvX = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const uvY = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    onLoupeMove(uvX, uvY);

    const drag = dragPanRef.current;
    if (!drag) return;
    if (drag.mode === "curtain") {
      onSplitCurtainChange?.(Math.max(0.05, Math.min(0.95, uvX)));
      return;
    }
    const dx = (e.clientX - drag.startX) / (rect.width * viewport.zoom);
    const dy = (e.clientY - drag.startY) / (rect.height * viewport.zoom);
    onViewportChange({
      ...viewport,
      panX: Math.max(-0.8, Math.min(0.8, drag.startPanX + dx)),
      panY: Math.max(-0.8, Math.min(0.8, drag.startPanY + dy)),
    });
  };

  const handlePointerUp = () => {
    dragPanRef.current = null;
  };

  const handleDoubleClick = () => {
    if (Math.abs(viewport.zoom - 1.0) < 0.08) {
      onViewportChange({ zoom: 2.5, panX: 0, panY: 0 });
    } else {
      onViewportChange({ zoom: 1.0, panX: 0, panY: 0 });
    }
  };

  return (
    <div
      ref={containerRef}
      onWheel={handleWheel}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={handlePointerUp}
      onDoubleClick={handleDoubleClick}
      className="relative h-full w-full overflow-hidden select-none"
      style={{
        background: "var(--alba-canvas)",
        cursor: loupe.active ? "none" : "grab",
        outline: active ? "1px solid var(--alba-accent)" : "1px solid var(--alba-border)",
        outlineOffset: -1,
      }}
    >
      <canvas ref={canvasRef} className="block h-full w-full" />

      {/* 顶部左上角极简标签（双镜 / 四方对照标识） */}
      {label && (
        <div
          className="pointer-events-none absolute top-2.5 left-2.5 flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium alba-glass"
          style={{
            borderColor: active ? "var(--alba-accent)" : "var(--alba-border)",
            color: "var(--alba-text)",
          }}
        >
          <span>{label}</span>
          {sublabel && (
            <span className="text-[10px]" style={{ color: "var(--alba-muted)" }}>
              · {sublabel}
            </span>
          )}
        </div>
      )}

      {/* 按住 `\` 原图对照徽标 */}
      {showOriginal && (
        <div
          className="pointer-events-none absolute top-2.5 right-2.5 rounded-full px-2.5 py-0.5 text-[11px] font-semibold"
          style={{
            background: "var(--alba-accent)",
            color: "var(--alba-accent-fg)",
          }}
        >
          原片直览 (\)
        </div>
      )}

      {/* 按住 Z 键 100% 光学放大镜状态提示 */}
      {loupe.active && (
        <div
          className="pointer-events-none absolute bottom-3 left-1/2 -translate-x-1/2 rounded-full border px-3 py-1 text-[11px] font-medium alba-glass"
          style={{
            borderColor: "var(--alba-accent)",
            color: "var(--alba-accent)",
          }}
        >
          100% 光学放大镜 (Z) · 原生 1:1 像素步进
        </div>
      )}

      {/* 卷帘标签 */}
      {splitCurtainX >= 0 && !showOriginal && (
        <>
          <div
            className="pointer-events-none absolute bottom-3 left-3 rounded px-2 py-0.5 text-[10px] alba-glass"
            style={{ color: "var(--alba-muted)" }}
          >
            原片 Before
          </div>
          <div
            className="pointer-events-none absolute right-3 bottom-3 rounded px-2 py-0.5 text-[10px] alba-glass"
            style={{ color: "var(--alba-accent)" }}
          >
            显影 After · 拖动中线卷帘
          </div>
        </>
      )}
    </div>
  );
};
