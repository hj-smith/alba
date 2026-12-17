import type { CropAspectPreset, CropRect, GeometryConfig, ViewportTransform } from "../types/alba";

/**
 * 计算 3×3 逆投影单应性矩阵（行主序 9 元数组）：
 * 将输出规范化图像 UV ∈ [0,1]² 逆向映射回源图像 UV ∈ [0,1]²，
 * 依次抵消：透视梯形校正（水平/垂直）+ 任意角度拉直旋转（保宽高比无拉伸）。
 */
export function computeInverseHomography(
  straightenDeg: number,
  perspectiveV: number,
  perspectiveH: number,
  imageAspect: number,
): [number, number, number, number, number, number, number, number, number] {
  const aspect = Math.max(0.1, imageAspect);
  const rad = (straightenDeg * Math.PI) / 180;
  const c = Math.cos(rad);
  const s = Math.sin(rad);

  // 拉直时自动轻度内接放大，避免小角度旋转露黑角
  const absC = Math.abs(c);
  const absS = Math.abs(s);
  const rotScale = Math.max(
    1.0,
    absC + absS * aspect,
    absC + absS / aspect,
  );
  // 适度限制大角度时自动缩放，防止 45° 裁得太狠
  const autoScale = 1.0 + (rotScale - 1.0) * 0.75;

  // 梯形透视系数（限制在安全范围内保证 w > 0.25 不翻折）
  const kv = (perspectiveV / 100) * 0.36;
  const kh = (perspectiveH / 100) * 0.36;

  // 对中心坐标 (u, v) = (uv - 0.5)，先施加透视缩放与梯形分母，再做等比例旋转：
  // 我们构造中心化坐标下的 3×3 矩阵 M_center，满足：
  //   [x', y', w']^T = M_center * [u, v, 1]^T
  //   src_uv = (x'/w' + 0.5, y'/w' + 0.5)
  // 旋转矩阵（考虑 imageAspect 使像素几何严格正交无畸变）：
  //   u_rot = (c * u + (s / aspect) * v) / autoScale
  //   v_rot = (-s * aspect * u + c * v) / autoScale
  const invScale = 1.0 / autoScale;
  const r00 = c * invScale;
  const r01 = (s / aspect) * invScale;
  const r10 = -s * aspect * invScale;
  const r11 = c * invScale;

  // 梯形逆映射：透视补偿时让画面收缩端拉宽、避免裁切外露
  const perspScale = 1.0 / (1.0 + Math.abs(kv) * 0.5 + Math.abs(kh) * 0.5);
  const p00 = r00 * perspScale;
  const p01 = r01 * perspScale;
  const p10 = r10 * perspScale;
  const p11 = r11 * perspScale;

  // 透视齐次行：[kh, kv, 1]
  // 将中心化矩阵 T(+0.5) * P * T(-0.5) 展开为 UV 空间 3×3 矩阵
  // 令 u = x - 0.5, v = y - 0.5:
  //   w = kh*(x - 0.5) + kv*(y - 0.5) + 1 = kh*x + kv*y + (1 - 0.5*kh - 0.5*kv)
  //   nx = p00*(x - 0.5) + p01*(y - 0.5) + 0.5 * w
  //   ny = p10*(x - 0.5) + p11*(y - 0.5) + 0.5 * w
  const h20 = kh;
  const h21 = kv;
  const h22 = 1.0 - 0.5 * kh - 0.5 * kv;

  const h00 = p00 + 0.5 * h20;
  const h01 = p01 + 0.5 * h21;
  const h02 = -0.5 * p00 - 0.5 * p01 + 0.5 * h22;

  const h10 = p10 + 0.5 * h20;
  const h11 = p11 + 0.5 * h21;
  const h12 = -0.5 * p10 - 0.5 * p11 + 0.5 * h22;

  return [h00, h01, h02, h10, h11, h12, h20, h21, h22];
}

/**
 * 与 WGSL 中 `map_canvas_uv_to_image_uv` 100% 一致的坐标正反映射，
 * 用于在 GpuViewport 上精准定位裁切框手柄、线性/径向蒙版控点与污点圆环！
 */
export function getEffectiveImageAspect(
  imageAspect: number,
  geometry: GeometryConfig,
  cropMode: boolean,
): number {
  if (cropMode) return Math.max(0.01, imageAspect);
  const cw = Math.max(0.02, geometry.crop.w);
  const ch = Math.max(0.02, geometry.crop.h);
  return Math.max(0.01, imageAspect * (cw / ch));
}

export function canvasUvToDisplayedUv(
  canvasUvX: number,
  canvasUvY: number,
  viewport: ViewportTransform,
  effAspect: number,
  canvasAspect: number,
): { x: number; y: number } {
  const zoom = Math.max(viewport.zoom, 0.05);
  let px = canvasUvX - 0.5;
  let py = canvasUvY - 0.5;
  if (canvasAspect > effAspect) {
    px *= canvasAspect / effAspect;
  } else {
    py *= effAspect / canvasAspect;
  }
  px /= zoom * 0.94;
  py /= zoom * 0.94;
  return {
    x: px + 0.5 - viewport.panX,
    y: py + 0.5 - viewport.panY,
  };
}

export function displayedUvToCanvasUv(
  dispX: number,
  dispY: number,
  viewport: ViewportTransform,
  effAspect: number,
  canvasAspect: number,
): { x: number; y: number } {
  const zoom = Math.max(viewport.zoom, 0.05);
  let px = (dispX - 0.5 + viewport.panX) * (zoom * 0.94);
  let py = (dispY - 0.5 + viewport.panY) * (zoom * 0.94);
  if (canvasAspect > effAspect) {
    px /= canvasAspect / effAspect;
  } else {
    py /= effAspect / canvasAspect;
  }
  return {
    x: px + 0.5,
    y: py + 0.5,
  };
}

/** 将“裁切后显示的 UV”映射到“完整图像空间 UV（0..1）”，用于蒙版/污点控点定位 */
export function displayedUvToImageUv(
  dispX: number,
  dispY: number,
  crop: CropRect,
  cropMode: boolean,
): { x: number; y: number } {
  if (cropMode) return { x: dispX, y: dispY };
  return {
    x: crop.x + dispX * crop.w,
    y: crop.y + dispY * crop.h,
  };
}

export function imageUvToDisplayedUv(
  imgX: number,
  imgY: number,
  crop: CropRect,
  cropMode: boolean,
): { x: number; y: number } {
  if (cropMode) return { x: imgX, y: imgY };
  return {
    x: (imgX - crop.x) / Math.max(0.01, crop.w),
    y: (imgY - crop.y) / Math.max(0.01, crop.h),
  };
}

export function getPresetAspectValue(
  preset: CropAspectPreset,
  originalAspect: number,
): number | null {
  switch (preset) {
    case "free":
      return null;
    case "original":
      return originalAspect;
    case "3:2":
      return 3 / 2;
    case "16:9":
      return 16 / 9;
    case "4:5":
      return 4 / 5;
    case "1:1":
      return 1;
    case "2.39:1":
      return 2.39;
  }
}

/** 根据目标画幅比例生成居中最大裁切框 */
export function fitCropToAspect(
  targetAspect: number | null,
  imageAspect: number,
): CropRect {
  if (!targetAspect) return { x: 0, y: 0, w: 1, h: 1 };
  const ratio = targetAspect / Math.max(0.01, imageAspect);
  if (ratio >= 1) {
    // 目标更宽，限制高度
    const h = Math.max(0.1, Math.min(1, 1 / ratio));
    return { x: 0, y: (1 - h) * 0.5, w: 1, h };
  } else {
    // 目标更高，限制宽度
    const w = Math.max(0.1, Math.min(1, ratio));
    return { x: (1 - w) * 0.5, y: 0, w, h: 1 };
  }
}
