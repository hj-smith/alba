import React, { useEffect, useLayoutEffect, useRef, useState } from "react";
import { WebGpuCanvasEngine, type RenderFrameParams } from "../canvas/WebGpuCanvas";
import type { GeneratedScene } from "../canvas/syntheticAssets";
import {
  canvasUvToDisplayedUv,
  displayedUvToCanvasUv,
  displayedUvToImageUv,
  getEffectiveImageAspect,
  getPresetAspectValue,
  imageUvToDisplayedUv,
} from "../lib/geometryMath";
import type {
  CanvasAiPin,
  CanvasTelemetry,
  CropRect,
  DarkroomToolMode,
  DevelopRecipe,
  LocalMaskLayer,
  LoupeState,
  SoftProofSpace,
  SpotHealMode,
  SpotHealPoint,
  ViewportTransform,
} from "../types/alba";

export type CanvasBlobExporter = (
  mimeType: string,
  quality: number,
  maxLongEdge: number,
) => Promise<Blob | null>;

interface GpuViewportProps {
  scene: GeneratedScene | null;
  isPlaceholderLoading?: boolean;
  darkroomBaseLoading?: boolean;
  darkroomBaseDcp?: string | null;
  bakedPreviewUrl?: string | null;
  bakedPreviewLabel?: string | null;
  onDismissBakedPreview?: () => void;
  recipe: DevelopRecipe;
  viewport: ViewportTransform;
  loupe: LoupeState;
  showOriginal: boolean;
  showClipping: boolean;
  splitCurtainX?: number;
  toolMode?: DarkroomToolMode;
  showMaskOverlay?: boolean;
  selectedMaskId?: string | null;
  selectedSpotId?: string | null;
  spotBrushMode?: SpotHealMode;
  spotBrushRadius?: number;
  spotBrushFeather?: number;
  spotBrushOpacity?: number;
  aiPins?: CanvasAiPin[];
  selectedPinId?: string | null;
  softProofSpace?: SoftProofSpace;
  softProofLabel?: string;
  softProofOutOfGamutPct?: number;
  softProofWarningUrl?: string | null;
  softProofFilter?: string;
  softProofPaperTint?: string | null;
  label?: string;
  sublabel?: string;
  active?: boolean;
  onViewportChange: (next: ViewportTransform) => void;
  onLoupeMove: (uvX: number, uvY: number) => void;
  onTelemetry?: (t: CanvasTelemetry) => void;
  onSelect?: () => void;
  onSplitCurtainChange?: (x: number) => void;
  onCropChange?: (nextCrop: CropRect) => void;
  onUpdateMask?: (maskId: string, patch: Partial<LocalMaskLayer>) => void;
  onAddSpot?: (spot: SpotHealPoint) => void;
  onUpdateSpot?: (spotId: string, patch: Partial<SpotHealPoint>) => void;
  onSelectSpot?: (spotId: string | null) => void;
  onAddPin?: (pin: CanvasAiPin) => void;
  onUpdatePin?: (pinId: string, patch: Partial<CanvasAiPin>) => void;
  onDeletePin?: (pinId: string) => void;
  onSelectPin?: (pinId: string | null) => void;
  onPinPopoverTopBandChange?: (inTopBand: boolean) => void;
  onRegisterExporter?: (exporter: CanvasBlobExporter | null) => void;
}

type CropHandleId = "nw" | "n" | "ne" | "e" | "se" | "s" | "sw" | "w" | "move";

export const GpuViewport: React.FC<GpuViewportProps> = ({
  scene,
  isPlaceholderLoading = false,
  darkroomBaseLoading = false,
  darkroomBaseDcp = null,
  bakedPreviewUrl = null,
  bakedPreviewLabel = null,
  onDismissBakedPreview,
  recipe,
  viewport,
  loupe,
  showOriginal,
  showClipping,
  splitCurtainX = -1,
  toolMode = "develop",
  showMaskOverlay = false,
  selectedMaskId = null,
  selectedSpotId = null,
  spotBrushMode = "heal",
  spotBrushRadius = 0.032,
  spotBrushFeather = 45,
  spotBrushOpacity = 100,
  aiPins = [],
  selectedPinId = null,
  softProofSpace = "off",
  softProofLabel,
  softProofOutOfGamutPct = 0,
  softProofWarningUrl = null,
  softProofFilter = "none",
  softProofPaperTint = null,
  label,
  sublabel,
  active = false,
  onViewportChange,
  onLoupeMove,
  onTelemetry,
  onSelect,
  onSplitCurtainChange,
  onCropChange,
  onUpdateMask,
  onAddSpot,
  onUpdateSpot,
  onSelectSpot,
  onAddPin,
  onUpdatePin,
  onDeletePin,
  onSelectPin,
  onPinPopoverTopBandChange,
  onRegisterExporter,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const engineRef = useRef<WebGpuCanvasEngine | null>(null);
  const [boxSize, setBoxSize] = useState({ w: 800, h: 600 });
  const [isNarrowWindow, setIsNarrowWindow] = useState(() =>
    typeof window !== "undefined" ? window.innerWidth <= 1120 : false,
  );

  useEffect(() => {
    const onResize = () => setIsNarrowWindow(window.innerWidth <= 1120);
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

  const isCompactHud = isNarrowWindow || boxSize.w <= 760;

  const cropMode = toolMode === "crop";
  const selectedMaskIndex = selectedMaskId
    ? recipe.masks.findIndex((m) => m.id === selectedMaskId)
    : -1;

  const latestParamsRef = useRef<RenderFrameParams>({
    recipe,
    viewport,
    loupe,
    showOriginal,
    showClipping,
    splitCurtainX,
    cropMode,
    showMaskOverlay,
    selectedMaskIndex,
  });
  latestParamsRef.current = {
    recipe,
    viewport,
    loupe,
    showOriginal,
    showClipping,
    splitCurtainX,
    cropMode,
    showMaskOverlay,
    selectedMaskIndex,
  };

  const [ready, setReady] = useState(false);

  const dragPanRef = useRef<{
    mode: "pan" | "curtain";
    startX: number;
    startY: number;
    startPanX: number;
    startPanY: number;
  } | null>(null);

  const cropDragRef = useRef<{
    handle: CropHandleId;
    startImgX: number;
    startImgY: number;
    startCrop: CropRect;
  } | null>(null);

  const maskDragRef = useRef<{
    maskId: string;
    part: "p1" | "p2" | "center" | "rx" | "ry" | "rotate";
    startMask: LocalMaskLayer;
  } | null>(null);

  const spotDragRef = useRef<{
    spotId: string;
    part: "dst" | "src";
  } | null>(null);

  const pinDragRef = useRef<{
    pinId: string;
    part: "center" | "radius";
    pinX: number;
    pinY: number;
  } | null>(null);

  const [hoveredPinId, setHoveredPinId] = useState<string | null>(null);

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
        if (scene) {
          engine.uploadScene(scene);
        }
        const rect = containerRef.current?.getBoundingClientRect();
        if (rect) {
          setBoxSize({ w: Math.max(1, rect.width), h: Math.max(1, rect.height) });
          engine.resize(rect.width, rect.height, window.devicePixelRatio || 1);
        }
        if (scene) {
          engine.render(latestParamsRef.current);
        }
        setReady(true);
        const liveTelemetry = engine.getTelemetry();
        onTelemetry?.(liveTelemetry);
        (window as unknown as Record<string, unknown>).__ALBA_TELEMETRY__ = liveTelemetry;
        // 暴露真 GPU 同步 4K 帧时基准压测句柄
        (window as unknown as Record<string, unknown>).__ALBA_BENCH__ = async (
          frames = 60,
          targetW = 3840,
          targetH = 2160,
        ) => {
          const eng = engineRef.current;
          if (!eng) return null;
          return eng.benchmarkGpu(latestParamsRef.current, frames, targetW, targetH);
        };
      })
      .catch((err) => {
        console.error("Alba GPU canvas init failed:", err);
      });

    return () => {
      cancelled = true;
      onRegisterExporter?.(null);
      engine.dispose();
      engineRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // 注册成片导出回调
  useEffect(() => {
    if (!ready || !onRegisterExporter) return;
    onRegisterExporter(async (mimeType, quality, maxLongEdge) => {
      if (!engineRef.current) return null;
      return engineRef.current.exportCurrentFrameBlob(
        latestParamsRef.current,
        mimeType,
        quality,
        maxLongEdge,
      );
    });
    return () => onRegisterExporter(null);
  }, [ready, onRegisterExporter]);

  // 切换照片时重新上传纹理
  useEffect(() => {
    if (!ready || !engineRef.current || !scene) return;
    engineRef.current.uploadScene(scene);
    engineRef.current.render(latestParamsRef.current);
    onTelemetry?.(engineRef.current.getTelemetry());
  }, [ready, scene, onTelemetry]);

  // 尺寸变化同步
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    const ro = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry || !engineRef.current) return;
      const { width, height } = entry.contentRect;
      setBoxSize({ w: Math.max(1, width), h: Math.max(1, height) });
      engineRef.current.resize(width, height, window.devicePixelRatio || 1);
      engineRef.current.render(latestParamsRef.current);
    });
    ro.observe(container);
    return () => ro.disconnect();
  }, []);

  // 参数/视口/放大镜/裁切/蒙版/污点变化 → 零拷贝 GPU 重绘
  useEffect(() => {
    if (!ready || !engineRef.current || !scene) return;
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
    scene,
    recipe,
    viewport,
    loupe,
    showOriginal,
    showClipping,
    splitCurtainX,
    cropMode,
    showMaskOverlay,
    selectedMaskIndex,
    onTelemetry,
  ]);

  const imgAspect = scene ? scene.width / Math.max(1, scene.height) : 1.5;
  const canvasAspect = boxSize.w / Math.max(1, boxSize.h);
  const effAspect = getEffectiveImageAspect(imgAspect, recipe.geometry, cropMode);

  // 屏幕坐标 <-> 图像归一化 UV（0..1）辅助函数（始终实时读取 rect 尺寸，杜绝 ResizeObserver 延迟错位）
  const clientToImgUv = (clientX: number, clientY: number) => {
    const rect = containerRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0 || rect.height <= 0) return { x: 0.5, y: 0.5 };
    const liveCanvasAspect = rect.width / Math.max(1, rect.height);
    const cuvX = (clientX - rect.left) / rect.width;
    const cuvY = (clientY - rect.top) / rect.height;
    const duv = canvasUvToDisplayedUv(cuvX, cuvY, viewport, effAspect, liveCanvasAspect);
    return displayedUvToImageUv(duv.x, duv.y, recipe.geometry.crop, cropMode);
  };

  const imgUvToPx = (imgX: number, imgY: number) => {
    const duv = imageUvToDisplayedUv(imgX, imgY, recipe.geometry.crop, cropMode);
    const cuv = displayedUvToCanvasUv(duv.x, duv.y, viewport, effAspect, canvasAspect);
    return { x: cuv.x * boxSize.w, y: cuv.y * boxSize.h };
  };

  // 短边图像比例半径 -> 屏幕像素半径
  const imgRadiusToPx = (rNorm: number) => {
    const p0 = imgUvToPx(0.5, 0.5);
    const p1 =
      imgAspect >= 1
        ? imgUvToPx(0.5, 0.5 + rNorm)
        : imgUvToPx(0.5 + rNorm, 0.5);
    return Math.max(6, Math.hypot(p1.x - p0.x, p1.y - p0.y));
  };

  const handleWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    e.preventDefault();
    // Pin-to-AI 模式：悬停或选中针点时滚轮直接调整针点半径
    if (toolMode === "pin" && onUpdatePin) {
      const targetId = hoveredPinId ?? selectedPinId;
      const targetPin = targetId ? aiPins.find((p) => p.id === targetId) : null;
      if (targetPin) {
        const delta = e.deltaY < 0 ? 0.012 : -0.012;
        const nextR = Number(Math.max(0.03, Math.min(0.35, targetPin.radius + delta)).toFixed(3));
        onUpdatePin(targetPin.id, { radius: nextR });
        return;
      }
    }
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

    // Pin-to-AI 落针模式：点击视口任意位置立即放置新编号空间针点（自动贴合图像边界，绝不丢点击）
    if (toolMode === "pin" && onAddPin) {
      const rawUv = clientToImgUv(e.clientX, e.clientY);
      const clampedX = Math.max(0.01, Math.min(0.99, rawUv.x));
      const clampedY = Math.max(0.01, Math.min(0.99, rawUv.y));
      const nextIndex = aiPins.reduce((acc, p) => Math.max(acc, p.index), 0) + 1;
      const newPin: CanvasAiPin = {
        id: `pin-${Date.now()}-${Math.random().toString(36).slice(2, 5)}`,
        index: nextIndex,
        x: Number(clampedX.toFixed(3)),
        y: Number(clampedY.toFixed(3)),
        radius: 0.11,
        note: `目标区域 #${nextIndex}`,
        enabled: true,
      };
      onAddPin(newPin);
      return;
    }

    // 污点消除模式：点击画布空白直接新建污点消除点（不设 16 点数据模型截断）
    if (toolMode === "spot" && onAddSpot) {
      const imgUv = clientToImgUv(e.clientX, e.clientY);
      if (imgUv.x >= 0 && imgUv.x <= 1 && imgUv.y >= 0 && imgUv.y <= 1) {
        const offset = Math.max(0.05, spotBrushRadius * 2.2);
        const srcX = imgUv.x + offset <= 0.96 ? imgUv.x + offset : Math.max(0.04, imgUv.x - offset);
        const srcY = imgUv.y;
        const newSpot: SpotHealPoint = {
          id: `spot-${Date.now()}-${Math.random().toString(36).slice(2, 5)}`,
          mode: spotBrushMode,
          x: Number(imgUv.x.toFixed(4)),
          y: Number(imgUv.y.toFixed(4)),
          srcX: Number(srcX.toFixed(4)),
          srcY: Number(srcY.toFixed(4)),
          radius: spotBrushRadius,
          feather: spotBrushFeather,
          opacity: spotBrushOpacity,
        };
        onAddSpot(newSpot);
        return;
      }
    }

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

    // 1. 裁切手柄拖拽
    if (cropDragRef.current && onCropChange) {
      const cd = cropDragRef.current;
      const cur = clientToImgUv(e.clientX, e.clientY);
      const dx = cur.x - cd.startImgX;
      const dy = cur.y - cd.startImgY;
      const sc = cd.startCrop;
      const minSize = 0.08;
      let { x, y, w, h } = sc;

      if (cd.handle === "move") {
        x = Math.max(0, Math.min(1 - w, sc.x + dx));
        y = Math.max(0, Math.min(1 - h, sc.y + dy));
      } else {
        let left = sc.x;
        let top = sc.y;
        let right = sc.x + sc.w;
        let bottom = sc.y + sc.h;

        if (cd.handle.includes("w")) left = Math.max(0, Math.min(right - minSize, sc.x + dx));
        if (cd.handle.includes("e")) right = Math.min(1, Math.max(left + minSize, sc.x + sc.w + dx));
        if (cd.handle.includes("n")) top = Math.max(0, Math.min(bottom - minSize, sc.y + dy));
        if (cd.handle.includes("s")) bottom = Math.min(1, Math.max(top + minSize, sc.y + sc.h + dy));

        w = right - left;
        h = bottom - top;

        // 若锁定画幅比例，自动约束 w/h
        const lockedAspect = getPresetAspectValue(recipe.geometry.aspectRatio, imgAspect);
        if (lockedAspect) {
          const uvRatio = lockedAspect / imgAspect; // w / h 应满足 uvRatio
          if (cd.handle === "n" || cd.handle === "s") {
            w = Math.min(1, h * uvRatio);
            left = Math.max(0, Math.min(1 - w, sc.x + (sc.w - w) * 0.5));
          } else {
            const targetH = w / uvRatio;
            if (targetH <= 1) {
              h = Math.max(minSize, targetH);
              if (cd.handle.includes("n")) top = Math.max(0, bottom - h);
              if (top + h > 1) top = 1 - h;
            } else {
              h = 1;
              top = 0;
              w = Math.min(1, h * uvRatio);
            }
          }
        }
        x = left;
        y = top;
      }

      onCropChange({
        x: Number(x.toFixed(4)),
        y: Number(y.toFixed(4)),
        w: Number(w.toFixed(4)),
        h: Number(h.toFixed(4)),
      });
      return;
    }

    // 2. 蒙版控点拖拽
    if (maskDragRef.current && onUpdateMask) {
      const md = maskDragRef.current;
      const cur = clientToImgUv(e.clientX, e.clientY);
      const cx = Math.max(0, Math.min(1, cur.x));
      const cy = Math.max(0, Math.min(1, cur.y));
      if (md.part === "p1") {
        onUpdateMask(md.maskId, { x1: Number(cx.toFixed(4)), y1: Number(cy.toFixed(4)) });
      } else if (md.part === "p2") {
        onUpdateMask(md.maskId, { x2: Number(cx.toFixed(4)), y2: Number(cy.toFixed(4)) });
      } else if (md.part === "center") {
        onUpdateMask(md.maskId, { cx: Number(cx.toFixed(4)), cy: Number(cy.toFixed(4)) });
      } else if (md.part === "rx") {
        const rad = (md.startMask.angleDeg * Math.PI) / 180;
        const dx = (cx - md.startMask.cx) * imgAspect;
        const dy = cy - md.startMask.cy;
        const proj = Math.abs(dx * Math.cos(rad) + dy * Math.sin(rad)) / imgAspect;
        onUpdateMask(md.maskId, { rx: Number(Math.max(0.04, Math.min(0.85, proj)).toFixed(4)) });
      } else if (md.part === "ry") {
        const rad = (md.startMask.angleDeg * Math.PI) / 180;
        const dx = (cx - md.startMask.cx) * imgAspect;
        const dy = cy - md.startMask.cy;
        const proj = Math.abs(-dx * Math.sin(rad) + dy * Math.cos(rad));
        onUpdateMask(md.maskId, { ry: Number(Math.max(0.04, Math.min(0.85, proj)).toFixed(4)) });
      } else if (md.part === "rotate") {
        const dx = (cx - md.startMask.cx) * imgAspect;
        const dy = cy - md.startMask.cy;
        const deg = Math.round((Math.atan2(dy, dx) * 180) / Math.PI);
        onUpdateMask(md.maskId, { angleDeg: deg });
      }
      return;
    }

    // 3. 污点圆环/源点拖拽
    if (spotDragRef.current && onUpdateSpot) {
      const sd = spotDragRef.current;
      const cur = clientToImgUv(e.clientX, e.clientY);
      const cx = Number(Math.max(0.01, Math.min(0.99, cur.x)).toFixed(4));
      const cy = Number(Math.max(0.01, Math.min(0.99, cur.y)).toFixed(4));
      if (sd.part === "dst") {
        onUpdateSpot(sd.spotId, { x: cx, y: cy });
      } else {
        onUpdateSpot(sd.spotId, { srcX: cx, srcY: cy });
      }
      return;
    }

    // 3.5 Pin-to-AI 针点位置/半径拖拽
    if (pinDragRef.current && onUpdatePin) {
      const pd = pinDragRef.current;
      const cur = clientToImgUv(e.clientX, e.clientY);
      if (pd.part === "center") {
        const cx = Number(Math.max(0.01, Math.min(0.99, cur.x)).toFixed(3));
        const cy = Number(Math.max(0.01, Math.min(0.99, cur.y)).toFixed(3));
        onUpdatePin(pd.pinId, { x: cx, y: cy });
      } else {
        const dx = (cur.x - pd.pinX) * (imgAspect >= 1 ? imgAspect : 1);
        const dy = (cur.y - pd.pinY) * (imgAspect < 1 ? 1 / imgAspect : 1);
        const dist = Math.hypot(dx, dy);
        const nextR = Number(Math.max(0.03, Math.min(0.35, dist)).toFixed(3));
        onUpdatePin(pd.pinId, { radius: nextR });
      }
      return;
    }

    // 4. 画布平移 / 卷帘拖拽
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
    cropDragRef.current = null;
    maskDragRef.current = null;
    spotDragRef.current = null;
    pinDragRef.current = null;
  };

  const handleDoubleClick = () => {
    if (toolMode === "spot" || toolMode === "crop" || toolMode === "pin") return;
    if (Math.abs(viewport.zoom - 1.0) < 0.08) {
      onViewportChange({ zoom: 2.5, panX: 0, panY: 0 });
    } else {
      onViewportChange({ zoom: 1.0, panX: 0, panY: 0 });
    }
  };

  // ── 裁切九宫格叠加数据 ──
  const cropBoxPx = (() => {
    if (!cropMode) return null;
    const tl = imgUvToPx(recipe.geometry.crop.x, recipe.geometry.crop.y);
    const br = imgUvToPx(
      recipe.geometry.crop.x + recipe.geometry.crop.w,
      recipe.geometry.crop.y + recipe.geometry.crop.h,
    );
    return {
      left: tl.x,
      top: tl.y,
      width: Math.max(8, br.x - tl.x),
      height: Math.max(8, br.y - tl.y),
    };
  })();

  const selectedMask =
    toolMode === "mask"
      ? recipe.masks.find((m) => m.id === selectedMaskId) ?? recipe.masks[0] ?? null
      : null;

  const startCropDrag = (e: React.PointerEvent, handle: CropHandleId) => {
    e.stopPropagation();
    if (e.button !== 0) return;
    const startUv = clientToImgUv(e.clientX, e.clientY);
    cropDragRef.current = {
      handle,
      startImgX: startUv.x,
      startImgY: startUv.y,
      startCrop: { ...recipe.geometry.crop },
    };
    containerRef.current?.setPointerCapture(e.pointerId);
  };

  const startMaskDrag = (
    e: React.PointerEvent,
    mask: LocalMaskLayer,
    part: "p1" | "p2" | "center" | "rx" | "ry" | "rotate",
  ) => {
    e.stopPropagation();
    if (e.button !== 0) return;
    maskDragRef.current = { maskId: mask.id, part, startMask: { ...mask } };
    containerRef.current?.setPointerCapture(e.pointerId);
  };

  const startSpotDrag = (e: React.PointerEvent, spotId: string, part: "dst" | "src") => {
    e.stopPropagation();
    if (e.button !== 0) return;
    onSelectSpot?.(spotId);
    spotDragRef.current = { spotId, part };
    containerRef.current?.setPointerCapture(e.pointerId);
  };

  const startPinDrag = (
    e: React.PointerEvent,
    pin: CanvasAiPin,
    part: "center" | "radius",
  ) => {
    e.stopPropagation();
    if (e.button !== 0) return;
    onSelectPin?.(pin.id);
    pinDragRef.current = { pinId: pin.id, part, pinX: pin.x, pinY: pin.y };
    containerRef.current?.setPointerCapture(e.pointerId);
  };

  const selectedPin =
    toolMode === "pin" && selectedPinId
      ? aiPins.find((p) => p.id === selectedPinId) ?? null
      : null;

  const selectedPinPopover = selectedPin
    ? (() => {
        const c = imgUvToPx(selectedPin.x, selectedPin.y);
        const rPx = Math.max(14, imgRadiusToPx(selectedPin.radius));
        const left = Math.max(12, Math.min(boxSize.w - 232, c.x - 108));
        const top = Math.max(44, Math.min(boxSize.h - 92, c.y + rPx + 10));
        return { left, top };
      })()
    : null;

  const pinPopoverInTopBand = Boolean(selectedPinPopover && selectedPinPopover.top < 84);
  useLayoutEffect(() => {
    onPinPopoverTopBandChange?.(pinPopoverInTopBand);
  }, [onPinPopoverTopBandChange, pinPopoverInTopBand]);

  return (
    <div
      ref={containerRef}
      data-testid="gpu-viewport"
      onWheel={handleWheel}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={handlePointerUp}
      onDoubleClick={handleDoubleClick}
      className="relative h-full w-full overflow-hidden select-none"
      style={{
        background: "var(--alba-canvas)",
        cursor: loupe.active
          ? "none"
          : toolMode === "spot" || toolMode === "pin"
            ? "crosshair"
            : toolMode === "crop"
              ? "default"
              : "grab",
        outline: active ? "1px solid var(--alba-accent)" : "1px solid var(--alba-border)",
        outlineOffset: -1,
      }}
    >
      <canvas
        ref={canvasRef}
        className="block h-full w-full transition-[filter] duration-200"
        style={{
          filter: !showOriginal && softProofSpace !== "off" ? softProofFilter : "none",
          opacity: scene ? 1 : 0,
        }}
      />

      {/* 真实 RAW 预览未到达时的暗房骨架占位态（绝不回退示例雪山！） */}
      {(!scene || isPlaceholderLoading) && (
        <div
          data-testid="raw-loading-placeholder"
          className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center gap-2"
          style={{ background: "var(--alba-canvas)", color: "var(--alba-muted)" }}
        >
          <div
            className="h-7 w-7 animate-spin rounded-full border-2 border-t-transparent"
            style={{ borderColor: "var(--alba-accent)", borderTopColor: "transparent" }}
          />
          <div className="text-[12px] font-medium">正在加载照片预览…</div>
          <div className="text-[10px]" style={{ color: "var(--alba-subtle)" }}>
            原片受只读保护，不会被修改
          </div>
        </div>
      )}

      {/* 服务器烘焙预览直显层（光学实验室 / AiProgram 独立渲染结果，绝不二次套用 WebGPU 配方） */}
      {bakedPreviewUrl && !showOriginal && (
        <div className="pointer-events-none absolute inset-0 flex items-center justify-center p-4" style={{ background: "rgba(16,16,18,0.92)" }}>
          <img
            src={bakedPreviewUrl}
            alt="高精度效果预览"
            className="max-h-full max-w-full object-contain shadow-2xl"
          />
          <div
            className="pointer-events-auto absolute bottom-14 left-1/2 flex -translate-x-1/2 items-center gap-2 rounded-full border px-3 py-1 text-[10px] shadow-lg alba-glass"
            style={{ borderColor: "var(--alba-accent)", color: "var(--alba-text)" }}
          >
            <span className="h-2 w-2 rounded-full" style={{ background: "var(--alba-accent)" }} />
            <span>
              高精度效果预览{bakedPreviewLabel ? ` · ${bakedPreviewLabel}` : ""} · 拖动任意滑块可返回实时编辑
            </span>
            {onDismissBakedPreview && (
              <button
                type="button"
                onClick={onDismissBakedPreview}
                className="rounded px-2 py-0.5 text-[10px] font-semibold"
                style={{ background: "var(--alba-accent)", color: "var(--alba-accent-fg)" }}
              >
                返回实时编辑
              </button>
            )}
          </div>
        </div>
      )}

      {/* 软打样后端真实超色域警示叠图（pointer-events-none 绝不吞点击） */}
      {!showOriginal && softProofSpace !== "off" && softProofWarningUrl && !bakedPreviewUrl && (
        <img
          src={softProofWarningUrl}
          alt="色彩预览超出范围提示"
          data-testid="soft-proof-warning-overlay"
          className="pointer-events-none absolute inset-0 h-full w-full object-contain p-[3%] opacity-80"
        />
      )}

      {/* 暗房 RAW 线性底图升级提示（置于底部悬浮灵动岛上方，绝不遮挡或截断） */}

      {/* 软打样艺术微喷纸白柔化薄层 */}
      {!showOriginal && softProofSpace !== "off" && softProofPaperTint && (
        <div
          className="pointer-events-none absolute inset-0"
          style={{
            background: softProofPaperTint,
            mixBlendMode: "screen",
          }}
        />
      )}

      {/* ── 1. R 键裁切交互层：九宫格辅助线 + 8 向手柄 ── */}
      {cropMode && cropBoxPx && (
        <div
          data-testid="crop-overlay"
          className="absolute"
          onPointerDown={(e) => startCropDrag(e, "move")}
          style={{
            left: cropBoxPx.left,
            top: cropBoxPx.top,
            width: cropBoxPx.width,
            height: cropBoxPx.height,
            border: "1.5px solid rgba(255,255,255,0.92)",
            boxShadow: "0 0 0 1px rgba(0,0,0,0.45)",
            cursor: "move",
          }}
        >
          {/* 黄金九宫格三分线 */}
          <div className="pointer-events-none absolute inset-0">
            <div className="absolute top-0 bottom-0 left-1/3 w-[1px] bg-white/35" />
            <div className="absolute top-0 bottom-0 left-2/3 w-[1px] bg-white/35" />
            <div className="absolute right-0 left-0 top-1/3 h-[1px] bg-white/35" />
            <div className="absolute right-0 left-0 top-2/3 h-[1px] bg-white/35" />
          </div>

          {/* 8 向裁切手柄 */}
          {(
            [
              { id: "nw", style: { left: -5, top: -5, cursor: "nwse-resize" } },
              { id: "n", style: { left: "50%", top: -5, transform: "translateX(-50%)", cursor: "ns-resize" } },
              { id: "ne", style: { right: -5, top: -5, cursor: "nesw-resize" } },
              { id: "e", style: { right: -5, top: "50%", transform: "translateY(-50%)", cursor: "ew-resize" } },
              { id: "se", style: { right: -5, bottom: -5, cursor: "nwse-resize" } },
              { id: "s", style: { left: "50%", bottom: -5, transform: "translateX(-50%)", cursor: "ns-resize" } },
              { id: "sw", style: { left: -5, bottom: -5, cursor: "nesw-resize" } },
              { id: "w", style: { left: -5, top: "50%", transform: "translateY(-50%)", cursor: "ew-resize" } },
            ] as Array<{ id: CropHandleId; style: React.CSSProperties }>
          ).map((h) => (
            <div
              key={h.id}
              data-testid={`crop-handle-${h.id}`}
              onPointerDown={(e) => startCropDrag(e, h.id)}
              className="absolute h-2.5 w-2.5 rounded-sm border border-black/60 shadow"
              style={{
                background: "var(--alba-accent)",
                ...h.style,
              }}
            />
          ))}
        </div>
      )}

      {/* ── 2. 局部蒙版画布控点手柄（线性渐变 / 径向椭圆 / AI 主体焦点） ── */}
      {selectedMask && selectedMask.enabled && (
        <svg
          data-testid="mask-handles-overlay"
          className="pointer-events-none absolute inset-0 h-full w-full overflow-visible"
        >
          {selectedMask.kind === "linear" && (() => {
            const p1 = imgUvToPx(selectedMask.x1, selectedMask.y1);
            const p2 = imgUvToPx(selectedMask.x2, selectedMask.y2);
            const mid = { x: (p1.x + p2.x) * 0.5, y: (p1.y + p2.y) * 0.5 };
            return (
              <g>
                <line
                  x1={p1.x}
                  y1={p1.y}
                  x2={p2.x}
                  y2={p2.y}
                  stroke="#e2b478"
                  strokeWidth={1.6}
                  strokeDasharray="4 3"
                />
                <circle cx={mid.x} cy={mid.y} r={3} fill="#fff" fillOpacity={0.75} />
                <circle
                  cx={p1.x}
                  cy={p1.y}
                  r={7}
                  fill="#e2b478"
                  stroke="#18181a"
                  strokeWidth={2}
                  style={{ pointerEvents: "auto", cursor: "grab" }}
                  onPointerDown={(e) => startMaskDrag(e, selectedMask, "p1")}
                />
                <circle
                  cx={p2.x}
                  cy={p2.y}
                  r={6.5}
                  fill="#18181a"
                  stroke="#e2b478"
                  strokeWidth={2}
                  style={{ pointerEvents: "auto", cursor: "grab" }}
                  onPointerDown={(e) => startMaskDrag(e, selectedMask, "p2")}
                />
              </g>
            );
          })()}

          {selectedMask.kind === "radial" && (() => {
            const c = imgUvToPx(selectedMask.cx, selectedMask.cy);
            const pRx = imgUvToPx(selectedMask.cx + selectedMask.rx, selectedMask.cy);
            const pRy = imgUvToPx(selectedMask.cx, selectedMask.cy + selectedMask.ry);
            const rxPx = Math.max(12, Math.abs(pRx.x - c.x));
            const ryPx = Math.max(12, Math.abs(pRy.y - c.y));
            const rad = (selectedMask.angleDeg * Math.PI) / 180;
            const hx = { x: c.x + Math.cos(rad) * rxPx, y: c.y + Math.sin(rad) * rxPx };
            const hy = { x: c.x - Math.sin(rad) * ryPx, y: c.y + Math.cos(rad) * ryPx };
            const hRot = {
              x: c.x + Math.cos(rad) * (rxPx + 22),
              y: c.y + Math.sin(rad) * (rxPx + 22),
            };
            return (
              <g>
                <ellipse
                  cx={c.x}
                  cy={c.y}
                  rx={rxPx}
                  ry={ryPx}
                  transform={`rotate(${selectedMask.angleDeg} ${c.x} ${c.y})`}
                  fill="none"
                  stroke="#e2b478"
                  strokeWidth={1.6}
                  strokeDasharray="5 3"
                />
                <line
                  x1={hx.x}
                  y1={hx.y}
                  x2={hRot.x}
                  y2={hRot.y}
                  stroke="#e2b478"
                  strokeWidth={1.2}
                />
                {/* 中心拖动点 */}
                <circle
                  cx={c.x}
                  cy={c.y}
                  r={6.5}
                  fill="#e2b478"
                  stroke="#18181a"
                  strokeWidth={2}
                  style={{ pointerEvents: "auto", cursor: "move" }}
                  onPointerDown={(e) => startMaskDrag(e, selectedMask, "center")}
                />
                {/* 长轴缩放手柄 */}
                <circle
                  cx={hx.x}
                  cy={hx.y}
                  r={5.5}
                  fill="#ffffff"
                  stroke="#18181a"
                  strokeWidth={1.5}
                  style={{ pointerEvents: "auto", cursor: "ew-resize" }}
                  onPointerDown={(e) => startMaskDrag(e, selectedMask, "rx")}
                />
                {/* 短轴缩放手柄 */}
                <circle
                  cx={hy.x}
                  cy={hy.y}
                  r={5.5}
                  fill="#ffffff"
                  stroke="#18181a"
                  strokeWidth={1.5}
                  style={{ pointerEvents: "auto", cursor: "ns-resize" }}
                  onPointerDown={(e) => startMaskDrag(e, selectedMask, "ry")}
                />
                {/* 旋转手柄 */}
                <circle
                  cx={hRot.x}
                  cy={hRot.y}
                  r={5}
                  fill="#e2b478"
                  stroke="#ffffff"
                  strokeWidth={1.5}
                  style={{ pointerEvents: "auto", cursor: "grab" }}
                  onPointerDown={(e) => startMaskDrag(e, selectedMask, "rotate")}
                />
              </g>
            );
          })()}

          {selectedMask.kind === "ai_subject" && (() => {
            const c = imgUvToPx(selectedMask.cx, selectedMask.cy);
            return (
              <circle
                cx={c.x}
                cy={c.y}
                r={7}
                fill="#e2b478"
                stroke="#18181a"
                strokeWidth={2}
                style={{ pointerEvents: "auto", cursor: "move" }}
                onPointerDown={(e) => startMaskDrag(e, selectedMask, "center")}
              />
            );
          })()}
        </svg>
      )}

      {/* ── 3. Q 键污点消除画布圆环与源点引导线 ── */}
      {toolMode === "spot" && recipe.spots.length > 0 && (
        <svg
          data-testid="spot-handles-overlay"
          className="pointer-events-none absolute inset-0 h-full w-full overflow-visible"
        >
          {recipe.spots.map((sp) => {
            const dst = imgUvToPx(sp.x, sp.y);
            const src = imgUvToPx(sp.srcX, sp.srcY);
            const rPx = imgRadiusToPx(sp.radius);
            const isSel = sp.id === selectedSpotId;
            return (
              <g key={sp.id}>
                <line
                  x1={src.x}
                  y1={src.y}
                  x2={dst.x}
                  y2={dst.y}
                  stroke={isSel ? "#e2b478" : "rgba(255,255,255,0.65)"}
                  strokeWidth={1.2}
                  strokeDasharray="3 3"
                />
                {/* 源点虚线圆环（可拖） */}
                <circle
                  cx={src.x}
                  cy={src.y}
                  r={rPx}
                  fill="rgba(255,255,255,0.06)"
                  stroke={isSel ? "#68c78a" : "rgba(255,255,255,0.6)"}
                  strokeWidth={1.4}
                  strokeDasharray="4 2"
                  style={{ pointerEvents: "auto", cursor: "move" }}
                  onPointerDown={(e) => startSpotDrag(e, sp.id, "src")}
                />
                {/* 目标修复圆环（可拖） */}
                <circle
                  cx={dst.x}
                  cy={dst.y}
                  r={rPx}
                  fill="rgba(226,180,120,0.08)"
                  stroke={isSel ? "#e2b478" : "rgba(255,255,255,0.88)"}
                  strokeWidth={isSel ? 2 : 1.5}
                  style={{ pointerEvents: "auto", cursor: "move" }}
                  onPointerDown={(e) => startSpotDrag(e, sp.id, "dst")}
                />
              </g>
            );
          })}
        </svg>
      )}

      {/* ── 4. P 键「所指即所得」Pin-to-AI 琥珀色瞄准圈层 ── */}
      {aiPins.length > 0 && (
        <svg
          data-testid="ai-pins-overlay"
          className="pointer-events-none absolute inset-0 h-full w-full overflow-visible"
          style={{ opacity: toolMode === "pin" ? 1 : 0.48 }}
        >
          {aiPins.map((pin) => {
            const c = imgUvToPx(pin.x, pin.y);
            const rPx = Math.max(14, imgRadiusToPx(pin.radius));
            const isSel = toolMode === "pin" && pin.id === selectedPinId;
            const interactive = toolMode === "pin";
            const strokeColor = !pin.enabled
              ? "rgba(180,180,190,0.45)"
              : isSel
                ? "#f5c47c"
                : "#e2b478";
            return (
              <g key={pin.id}>
                {/* 琥珀脉冲外环 */}
                <circle
                  cx={c.x}
                  cy={c.y}
                  r={rPx + 4}
                  fill="none"
                  stroke={strokeColor}
                  strokeOpacity={0.35}
                  strokeWidth={1.2}
                  className="animate-pulse"
                />
                {/* 柔和外发光范围圈 */}
                <circle
                  cx={c.x}
                  cy={c.y}
                  r={rPx}
                  fill={isSel ? "rgba(226,180,120,0.14)" : "rgba(226,180,120,0.06)"}
                  stroke={strokeColor}
                  strokeWidth={isSel ? 2 : 1.4}
                  strokeDasharray={pin.enabled ? "5 3" : "2 4"}
                  style={{
                    pointerEvents: interactive ? "auto" : "none",
                    cursor: interactive ? "move" : "default",
                  }}
                  onPointerEnter={() => setHoveredPinId(pin.id)}
                  onPointerLeave={() => setHoveredPinId((cur) => (cur === pin.id ? null : cur))}
                  onPointerDown={(e) => interactive && startPinDrag(e, pin, "center")}
                  onDoubleClick={(e) => {
                    if (!interactive) return;
                    e.stopPropagation();
                    onDeletePin?.(pin.id);
                  }}
                />
                {/* 精密十字瞄准线 */}
                <line x1={c.x - 9} y1={c.y} x2={c.x - 3} y2={c.y} stroke={strokeColor} strokeWidth={1.3} />
                <line x1={c.x + 3} y1={c.y} x2={c.x + 9} y2={c.y} stroke={strokeColor} strokeWidth={1.3} />
                <line x1={c.x} y1={c.y - 9} x2={c.x} y2={c.y - 3} stroke={strokeColor} strokeWidth={1.3} />
                <line x1={c.x} y1={c.y + 3} x2={c.x} y2={c.y + 9} stroke={strokeColor} strokeWidth={1.3} />
                {/* 中心编号徽章（靠近顶部 HUD 时自动下翻到圆圈下方，避免被软打样/模式徽标遮挡） */}
                {(() => {
                  const flipBelow = c.y - rPx - 21 < 42;
                  const badgeCy = flipBelow ? c.y + rPx + 11 : c.y - rPx - 11;
                  const textY = badgeCy + 3.5;
                  return (
                    <>
                      <g
                        data-testid={`ai-pin-badge-${pin.index}`}
                        style={{
                          pointerEvents: interactive ? "auto" : "none",
                          cursor: interactive ? "move" : "default",
                        }}
                        onPointerEnter={() => setHoveredPinId(pin.id)}
                        onPointerLeave={() => setHoveredPinId((cur) => (cur === pin.id ? null : cur))}
                        onPointerDown={(e) => interactive && startPinDrag(e, pin, "center")}
                        onDoubleClick={(e) => {
                          if (!interactive) return;
                          e.stopPropagation();
                          onDeletePin?.(pin.id);
                        }}
                      >
                        <circle
                          cx={c.x}
                          cy={badgeCy}
                          r={10}
                          fill={isSel ? "#e2b478" : "rgba(24,24,26,0.88)"}
                          stroke={strokeColor}
                          strokeWidth={1.5}
                        />
                        <text
                          x={c.x}
                          y={textY}
                          textAnchor="middle"
                          fontSize={9.5}
                          fontWeight={700}
                          fontFamily="ui-monospace, monospace"
                          fill={isSel ? "#18181a" : "#f5c47c"}
                        >
                          #{pin.index}
                        </text>
                      </g>
                      {/* 批注短标签 */}
                      {pin.note && (
                        <text
                          data-testid={`ai-pin-note-${pin.index}`}
                          x={c.x + 14}
                          y={textY}
                          fontSize={10}
                          fontWeight={500}
                          fill="#f4f0e8"
                          style={{ textShadow: "0 1px 4px rgba(0,0,0,0.9)" }}
                        >
                          {pin.note}
                        </text>
                      )}
                    </>
                  );
                })()}
                {/* 边缘半径拖拽手柄（仅 pin 模式显示） */}
                {interactive && (
                  <circle
                    cx={c.x + rPx}
                    cy={c.y}
                    r={5.5}
                    fill="#18181a"
                    stroke="#f5c47c"
                    strokeWidth={2}
                    style={{ pointerEvents: "auto", cursor: "ew-resize" }}
                    onPointerEnter={() => setHoveredPinId(pin.id)}
                    onPointerLeave={() => setHoveredPinId((cur) => (cur === pin.id ? null : cur))}
                    onPointerDown={(e) => startPinDrag(e, pin, "radius")}
                  />
                )}
              </g>
            );
          })}
        </svg>
      )}

      {/* Pin-to-AI 选中针点就地中文批注浮窗 */}
      {selectedPin && selectedPinPopover && (
          <div
            data-testid="pin-note-popover"
            onPointerDown={(e) => e.stopPropagation()}
            onWheel={(e) => e.stopPropagation()}
            className="absolute z-20 w-[220px] rounded-xl border p-2 shadow-xl alba-glass"
            style={{
              left: selectedPinPopover.left,
              top: selectedPinPopover.top,
              borderColor: "var(--alba-accent)",
              color: "var(--alba-text)",
            }}
          >
            <div className="mb-1 flex items-center justify-between text-[10px]">
              <span
                className="font-mono font-semibold"
                style={{ color: "var(--alba-accent)" }}
                title={`位置 (${selectedPin.x.toFixed(2)}, ${selectedPin.y.toFixed(2)})`}
              >
                标点 #{selectedPin.index} · 范围 {Math.round(selectedPin.radius * 100)}%
              </span>
              <button
                type="button"
                onClick={() => onDeletePin?.(selectedPin.id)}
                className="rounded px-1 text-[9px] hover:opacity-80"
                style={{ color: "var(--alba-danger)" }}
              >
                删除
              </button>
            </div>
            <input
              type="text"
              value={selectedPin.note}
              onChange={(e) => onUpdatePin?.(selectedPin.id, { note: e.target.value })}
              placeholder="输入批注，如：压暗雪坡高光…"
              className="w-full rounded border px-2 py-1 text-[11px] outline-none"
              style={{
                background: "var(--alba-surface)",
                borderColor: "var(--alba-border-strong)",
                color: "var(--alba-text)",
              }}
            />
          </div>
      )}

      {/* 顶部统一非重叠自适应 HUD 行（小窗 <=1120px 精简单行，绝不换行压住落针 #1 标签） */}
      <div
        data-testid="viewport-top-hud"
        className="pointer-events-none absolute inset-x-2.5 top-2 z-10 flex flex-nowrap items-center justify-between gap-1.5"
      >
        <div className="flex min-w-0 items-center gap-1.5 overflow-hidden">
          {label && (
            <div
              data-testid="viewport-label-badge"
              className="flex shrink-0 items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium whitespace-nowrap alba-glass"
              style={{
                borderColor: active ? "var(--alba-accent)" : "var(--alba-border)",
                color: "var(--alba-text)",
              }}
            >
              <span>{label}</span>
              {sublabel && !isCompactHud && (
                <span className="text-[10px]" style={{ color: "var(--alba-muted)" }}>
                  · {sublabel}
                </span>
              )}
            </div>
          )}

          {cropMode && (
            <div
              data-testid="viewport-mode-badge"
              className="min-w-0 truncate rounded-full border px-2.5 py-0.5 text-[10.5px] font-medium whitespace-nowrap alba-glass"
              style={{ borderColor: "var(--alba-accent)", color: "var(--alba-accent)" }}
            >
              {isCompactHud
                ? "裁切 (R) · 拖手柄构图 · Esc"
                : "裁切模式 (R) · 拖动 8 向手柄构图 · Esc 退出"}
            </div>
          )}

          {toolMode === "spot" && (
            <div
              data-testid="viewport-mode-badge"
              className="min-w-0 truncate rounded-full border px-2.5 py-0.5 text-[10.5px] font-medium whitespace-nowrap alba-glass"
              style={{ borderColor: "var(--alba-accent)", color: "var(--alba-accent)" }}
            >
              {isCompactHud
                ? "污点 (Q) · 点击放置 · 拖绿环调源"
                : "污点消除 (Q) · 点击放置消除点 · 拖拽绿虚线圆环调整采样源"}
            </div>
          )}

          {toolMode === "pin" && (
            <div
              data-testid="viewport-mode-badge"
              className="min-w-0 truncate rounded-full border px-2.5 py-0.5 text-[10.5px] font-medium whitespace-nowrap alba-glass"
              style={{ borderColor: "var(--alba-accent)", color: "var(--alba-accent)" }}
              title="画面标点修图 (P) · 点击画面标点 · 拖边缘手柄或滚轮调范围 · 双击删除"
            >
              {isCompactHud
                ? "标点 (P) · 点击标点 · 滚轮调范围"
                : "画面标点 (P) · 点击画面标点 · 拖边缘手柄或滚轮调范围 · 双击删除"}
            </div>
          )}
        </div>

        <div className="ml-auto flex shrink-0 items-center justify-end gap-1.5">
          {(recipe.masks.length > 8 || recipe.spots.length > 16) && !bakedPreviewUrl && !isCompactHud && (
            <div
              data-testid="viewport-local-budget-badge"
              className="rounded-full border px-2.5 py-0.5 text-[10px] whitespace-nowrap alba-glass"
              style={{ borderColor: "var(--alba-accent)", color: "var(--alba-text)" }}
            >
              {recipe.masks.length > 8
                ? `画布预览前 8 层蒙版，保存与导出完整保留全部 ${recipe.masks.length} 层`
                : `画布预览前 16 个污点，保存与导出完整保留全部 ${recipe.spots.length} 个`}
            </div>
          )}

          {softProofSpace !== "off" && !showOriginal && (
            <div
              data-testid="soft-proof-badge"
              title={`色彩预览 · ${softProofLabel ?? softProofSpace} · 超出色彩范围 ${softProofOutOfGamutPct.toFixed(1)}%`}
              className="flex shrink-0 items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-medium whitespace-nowrap alba-glass"
              style={{
                borderColor: softProofOutOfGamutPct > 4 ? "var(--alba-danger)" : "var(--alba-accent)",
                color: "var(--alba-text)",
              }}
            >
              <span
                className="h-1.5 w-1.5 shrink-0 rounded-full"
                style={{
                  background: softProofOutOfGamutPct > 4 ? "var(--alba-danger)" : "var(--alba-ok)",
                }}
              />
              <span>
                {isCompactHud
                  ? softProofSpace === "srgb"
                    ? "sRGB"
                    : softProofSpace === "display-p3"
                      ? "P3"
                      : softProofSpace === "adobe-rgb"
                        ? "印刷"
                        : "纸白"
                  : `色彩预览 · ${softProofLabel ?? softProofSpace}`}
              </span>
              <span
                className="font-mono tabular-nums"
                style={{
                  color: softProofOutOfGamutPct > 4 ? "#ff8b82" : "var(--alba-muted)",
                }}
              >
                {isCompactHud
                  ? `${softProofOutOfGamutPct.toFixed(1)}%`
                  : `超出范围 ${softProofOutOfGamutPct.toFixed(1)}%`}
              </span>
            </div>
          )}

          {showOriginal && (
            <div
              className="rounded-full px-2.5 py-0.5 text-[11px] font-semibold whitespace-nowrap"
              style={{
                background: "var(--alba-accent)",
                color: "var(--alba-accent-fg)",
              }}
            >
              原图 (\)
            </div>
          )}
        </div>
      </div>

      {/* 底部统一安全状态行（位于中央底部悬浮液态玻璃岛上方 bottom-14，避免与浮岛重叠截断） */}
      <div
        data-testid="viewport-bottom-hud"
        className="pointer-events-none absolute inset-x-3 bottom-14 z-10 flex flex-wrap items-center justify-between gap-1.5"
      >
        <div className="flex flex-wrap items-center gap-1.5">
          {showMaskOverlay && (
            <div
              data-testid="mask-overlay-badge"
              className="rounded-full border px-2.5 py-0.5 text-[10px] font-semibold whitespace-nowrap alba-glass"
              style={{ borderColor: "var(--alba-danger)", color: "#ff8b82" }}
            >
              选区红色叠加 · 开 (O)
            </div>
          )}
          {splitCurtainX >= 0 && !showOriginal && (
            <div
              className="rounded px-2 py-0.5 text-[10px] whitespace-nowrap alba-glass"
              style={{ color: "var(--alba-muted)" }}
            >
              原图
            </div>
          )}
        </div>

        <div className="flex flex-wrap items-center justify-center gap-1.5">
          {loupe.active && (
            <div
              className="rounded-full border px-3 py-0.5 text-[11px] font-medium whitespace-nowrap alba-glass"
              style={{
                borderColor: "var(--alba-accent)",
                color: "var(--alba-accent)",
              }}
            >
              1:1 放大镜 (Z) · 100% 细节视图
            </div>
          )}
        </div>

        <div className="ml-auto flex flex-wrap items-center justify-end gap-1.5">
          {darkroomBaseLoading && (
            <div
              data-testid="darkroom-base-status-pill"
              className="rounded-full border px-2.5 py-0.5 text-[10px] whitespace-nowrap alba-glass"
              style={{ borderColor: "var(--alba-border-strong)", color: "var(--alba-muted)" }}
            >
              正在加载高清原片底图…
            </div>
          )}
          {!darkroomBaseLoading && darkroomBaseDcp && !bakedPreviewUrl && (
            <div
              data-testid="darkroom-base-status-pill"
              className="rounded-full border px-2.5 py-0.5 font-mono text-[9.5px] whitespace-nowrap alba-glass"
              style={{ borderColor: "var(--alba-border)", color: "var(--alba-muted)" }}
            >
              原片底图 · {darkroomBaseDcp}
            </div>
          )}
          {splitCurtainX >= 0 && !showOriginal && (
            <div
              className="rounded px-2 py-0.5 text-[10px] whitespace-nowrap alba-glass"
              style={{ color: "var(--alba-accent)" }}
            >
              调色后 · 拖动中线对比
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
