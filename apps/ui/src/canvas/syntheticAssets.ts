import type { LutPresetId, PhotoAsset } from "../types/alba";

export interface GeneratedScene {
  width: number;
  height: number;
  canvas: HTMLCanvasElement;
  dataUrl: string;
  smallPixels: Uint8ClampedArray;
  smallWidth: number;
  smallHeight: number;
  /** 内容代次标识，防止等尺寸新旧代理缩略图串缓存 */
  sceneRevision: string;
  /** 可选：真 Scene-Linear Rec.2020 RGBA16F 线性代理数据（零二次色调映射） */
  isLinearRec2020?: boolean;
  linearRgba16f?: Uint16Array;
}

let sceneRevisionCounter = 0;

function fnv1aHashSample(pixels: Uint8ClampedArray): string {
  let h = 2166136261 >>> 0;
  const step = Math.max(4, Math.floor(pixels.length / 512) * 4);
  for (let i = 0; i < pixels.length; i += step) {
    h ^= pixels[i];
    h = Math.imul(h, 16777619) >>> 0;
    h ^= pixels[i + 1];
    h = Math.imul(h, 16777619) >>> 0;
    h ^= pixels[i + 2];
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h.toString(16);
}

export const MAX_LINEAR_F16_SCENES = 8;
const MAX_CACHED_IMAGE_SCENES = 64;
const sceneCache = new Map<string, GeneratedScene>();
const imageSceneKeys = new Set<string>();

/**
 * 生成高保真合成摄影测试样片（模拟 45MP NEF / 100MP DNG 线性代理纹理）：
 * 包含高动态雪峰高光、深暗部松林纹理、平滑天空色阶、高频山脊细节（供 Z 键 100% 放大镜检视）
 * 以及底部微距色卡参考带，确保无外部 RAW 文件也能真实压测 AgX/OkLCh/LUT/溢出告警。
 */
export function getOrCreateScene(
  sceneKind: PhotoAsset["sceneKind"],
  width = 1600,
  height = 1066,
): GeneratedScene {
  const key = `${sceneKind}_${width}x${height}`;
  const cached = sceneCache.get(key);
  if (cached) return cached;

  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) {
    throw new Error("无法创建 2D 合成画布上下文");
  }

  // 1. 天空与光照基调
  const skyGrad = ctx.createLinearGradient(0, 0, 0, height * 0.68);
  if (sceneKind === "alpine-sunrise") {
    skyGrad.addColorStop(0.0, "#101c33");
    skyGrad.addColorStop(0.35, "#23446d");
    skyGrad.addColorStop(0.68, "#7e8ca6");
    skyGrad.addColorStop(0.88, "#e3b384");
    skyGrad.addColorStop(1.0, "#fff2da");
  } else if (sceneKind === "alpine-forest") {
    skyGrad.addColorStop(0.0, "#1f343d");
    skyGrad.addColorStop(0.5, "#5c7d85");
    skyGrad.addColorStop(0.85, "#c5d1cc");
    skyGrad.addColorStop(1.0, "#e6e1d3");
  } else if (sceneKind === "dji-ridge") {
    skyGrad.addColorStop(0.0, "#0b1a36");
    skyGrad.addColorStop(0.45, "#295382");
    skyGrad.addColorStop(0.82, "#8db0cc");
    skyGrad.addColorStop(1.0, "#f5ddc2");
  } else {
    skyGrad.addColorStop(0.0, "#060b18");
    skyGrad.addColorStop(0.42, "#132345");
    skyGrad.addColorStop(0.76, "#2c3c63");
    skyGrad.addColorStop(1.0, "#755966");
  }
  ctx.fillStyle = skyGrad;
  ctx.fillRect(0, 0, width, height);

  // 2. 太阳 / 晨曦高亮溢出区（测试 AgX 高光滚降与 R/G/B 溢出警示）
  const sunX =
    sceneKind === "alpine-sunrise"
      ? width * 0.64
      : sceneKind === "blue-hour-city"
        ? width * 0.25
        : width * 0.72;
  const sunY = sceneKind === "blue-hour-city" ? height * 0.62 : height * 0.34;
  const sunGlow = ctx.createRadialGradient(sunX, sunY, 6, sunX, sunY, width * 0.28);
  if (sceneKind === "blue-hour-city") {
    sunGlow.addColorStop(0.0, "rgba(255, 224, 178, 0.96)");
    sunGlow.addColorStop(0.18, "rgba(246, 152, 84, 0.45)");
    sunGlow.addColorStop(1.0, "rgba(20, 32, 64, 0.0)");
  } else {
    sunGlow.addColorStop(0.0, "rgba(255, 253, 245, 1.0)");
    sunGlow.addColorStop(0.12, "rgba(255, 232, 185, 0.85)");
    sunGlow.addColorStop(0.42, "rgba(235, 168, 108, 0.28)");
    sunGlow.addColorStop(1.0, "rgba(235, 168, 108, 0.0)");
  }
  ctx.fillStyle = sunGlow;
  ctx.fillRect(0, 0, width, height);

  // 3. 远景雪山轮廓 + 向阳金峰高光与背阴青蓝阴影
  const drawMountainLayer = (
    baseY: number,
    amp: number,
    freq: number,
    seed: number,
    litColor: string,
    shadeColor: string,
    snowLine?: number,
  ) => {
    const pts: Array<[number, number]> = [];
    for (let x = 0; x <= width; x += 6) {
      const nx = x / width;
      const h1 = Math.sin(nx * Math.PI * freq + seed) * amp;
      const h2 = Math.sin(nx * Math.PI * freq * 2.3 + seed * 1.7) * (amp * 0.42);
      const h3 = Math.cos(nx * Math.PI * freq * 5.7 + seed * 2.9) * (amp * 0.16);
      const h4 = Math.sin(nx * Math.PI * freq * 13.1 + seed) * (amp * 0.05);
      const peakBoost = Math.exp(-Math.pow((nx - 0.52) * 3.8, 2)) * amp * 1.15;
      const y = baseY - (h1 + h2 + h3 + h4 + peakBoost);
      pts.push([x, y]);
    }

    ctx.beginPath();
    ctx.moveTo(0, height);
    for (const [x, y] of pts) ctx.lineTo(x, y);
    ctx.lineTo(width, height);
    ctx.closePath();

    const mGrad = ctx.createLinearGradient(0, baseY - amp * 2, 0, height);
    mGrad.addColorStop(0.0, litColor);
    mGrad.addColorStop(0.45, shadeColor);
    mGrad.addColorStop(1.0, "#0b0f14");
    ctx.fillStyle = mGrad;
    ctx.fill();

    // 柔和雪线光影与大气层次过渡（无生硬折线，适合真实 AgX/细节/放大镜检视）
    if (snowLine !== undefined) {
      ctx.save();
      ctx.clip();
      const ridgeGlow = ctx.createLinearGradient(0, baseY - amp * 1.9, 0, snowLine + 90);
      ridgeGlow.addColorStop(0.0, "rgba(255, 245, 224, 0.52)");
      ridgeGlow.addColorStop(0.38, "rgba(232, 206, 178, 0.22)");
      ridgeGlow.addColorStop(0.75, "rgba(56, 82, 118, 0.14)");
      ridgeGlow.addColorStop(1.0, "rgba(18, 28, 46, 0.0)");
      ctx.fillStyle = ridgeGlow;
      ctx.fillRect(0, baseY - amp * 2.2, width, height);

      // 细腻山脊向阳金边轮廓线
      ctx.strokeStyle = "rgba(255, 238, 206, 0.38)";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      for (let i = 0; i < pts.length; i++) {
        const [x, y] = pts[i];
        if (i === 0) ctx.moveTo(x, y + 1);
        else ctx.lineTo(x, y + 1);
      }
      ctx.stroke();

      // 柔和山谷薄雾带
      const valleyMist = ctx.createLinearGradient(0, baseY - 24, 0, baseY + 120);
      valleyMist.addColorStop(0.0, "rgba(195, 210, 228, 0.0)");
      valleyMist.addColorStop(0.55, "rgba(195, 210, 228, 0.16)");
      valleyMist.addColorStop(1.0, "rgba(16, 22, 34, 0.0)");
      ctx.fillStyle = valleyMist;
      ctx.fillRect(0, baseY - 24, width, 150);
      ctx.restore();
    }
  };

  if (sceneKind === "alpine-sunrise") {
    drawMountainLayer(
      height * 0.62,
      height * 0.16,
      2.1,
      0.8,
      "#fff4e0",
      "#526685",
      height * 0.52,
    );
    drawMountainLayer(
      height * 0.72,
      height * 0.1,
      3.4,
      2.3,
      "#6e5e4f",
      "#232a33",
      height * 0.64,
    );
    drawMountainLayer(height * 0.84, height * 0.06, 5.2, 4.1, "#2f3d28", "#101614");
  } else if (sceneKind === "alpine-forest") {
    drawMountainLayer(
      height * 0.56,
      height * 0.12,
      1.8,
      1.6,
      "#d5e0df",
      "#3d5a61",
      height * 0.48,
    );
    drawMountainLayer(height * 0.72, height * 0.09, 3.8, 3.2, "#3a5a3c", "#142218");
    drawMountainLayer(height * 0.85, height * 0.05, 6.2, 5.1, "#20331e", "#09100b");
  } else if (sceneKind === "dji-ridge") {
    drawMountainLayer(
      height * 0.54,
      height * 0.18,
      2.6,
      0.4,
      "#f7e6cf",
      "#475d78",
      height * 0.48,
    );
    drawMountainLayer(
      height * 0.7,
      height * 0.12,
      4.1,
      1.9,
      "#9b7854",
      "#2b3440",
      height * 0.62,
    );
    drawMountainLayer(height * 0.85, height * 0.05, 7.0, 3.7, "#3a4635", "#111613");
  } else {
    // 蓝调时刻城市天际线与灯火
    drawMountainLayer(height * 0.72, height * 0.06, 2.2, 1.2, "#24304a", "#0d1220");
    // 城市剪影与高频暖光窗格
    const bCount = 38;
    for (let i = 0; i < bCount; i++) {
      const bx = (i / bCount) * width;
      const bw = width / bCount + 4;
      const bh = height * (0.14 + ((i * 37) % 19) * 0.015);
      const by = height * 0.78 - bh;
      ctx.fillStyle = i % 3 === 0 ? "#121827" : "#182034";
      ctx.fillRect(bx, by, bw - 2, bh + height * 0.25);
      // 窗户暖灯（高对比微小高光点）
      for (let wy = by + 10; wy < height * 0.76; wy += 11) {
        for (let wx = bx + 5; wx < bx + bw - 7; wx += 9) {
          if (((Math.floor(wx * 3 + wy * 7 + i * 13)) % 5) === 0) {
            ctx.fillStyle =
              ((wx + wy) % 3 === 0) ? "rgba(255, 214, 150, 0.9)" : "rgba(182, 224, 255, 0.65)";
            ctx.fillRect(wx, wy, 4, 5);
          }
        }
      }
    }
  }

  // 4. 湖面/前景倒影与精细波纹
  const waterY = height * 0.78;
  const waterGrad = ctx.createLinearGradient(0, waterY, 0, height);
  if (sceneKind === "blue-hour-city") {
    waterGrad.addColorStop(0, "rgba(22, 34, 62, 0.92)");
    waterGrad.addColorStop(1, "rgba(7, 10, 18, 0.98)");
  } else if (sceneKind === "alpine-forest") {
    waterGrad.addColorStop(0, "rgba(38, 72, 74, 0.88)");
    waterGrad.addColorStop(1, "rgba(12, 24, 24, 0.96)");
  } else {
    waterGrad.addColorStop(0, "rgba(78, 96, 118, 0.85)");
    waterGrad.addColorStop(1, "rgba(16, 22, 30, 0.96)");
  }
  ctx.fillStyle = waterGrad;
  ctx.fillRect(0, waterY, width, height - waterY);

  // 高频水面金色/青色微光纹（方便 100% 放大镜检查分辨率与锐利边缘）
  for (let y = waterY + 4; y < height - 10; y += 5) {
    const t = (y - waterY) / (height - waterY);
    const span = (1 - t * 0.55) * width * 0.24;
    ctx.fillStyle =
      sceneKind === "blue-hour-city"
        ? `rgba(255, 198, 128, ${0.32 * (1 - t * 0.6)})`
        : `rgba(255, 232, 192, ${0.28 * (1 - t * 0.5)})`;
    const offset = Math.sin(y * 0.45) * 18;
    ctx.fillRect(sunX - span * 0.5 + offset, y, span, 1.8);
  }

  // 5. 右下角超微光学校准参考块（模拟 ColorChecker 6 色块，供精确检验 OkLCh/白平衡/AgX）
  const swatches = ["#c95d4c", "#d99b4e", "#6da35b", "#4c88b8", "#8d63a8", "#d4d4d8"];
  const sw = 18;
  const sh = 12;
  const baseX = width - swatches.length * (sw + 3) - 20;
  const baseY = height - sh - 18;
  ctx.fillStyle = "rgba(18, 18, 20, 0.55)";
  ctx.fillRect(baseX - 5, baseY - 5, swatches.length * (sw + 3) + 7, sh + 10);
  swatches.forEach((hex, idx) => {
    ctx.fillStyle = hex;
    ctx.fillRect(baseX + idx * (sw + 3), baseY, sw, sh);
  });

  // 6. 生成 160×106 轻量直方图计算缓冲（绝不阻塞主渲染管线）
  const smallWidth = 160;
  const smallHeight = 106;
  const smallCanvas = document.createElement("canvas");
  smallCanvas.width = smallWidth;
  smallCanvas.height = smallHeight;
  const sctx = smallCanvas.getContext("2d", { willReadFrequently: true })!;
  sctx.drawImage(canvas, 0, 0, smallWidth, smallHeight);
  const smallPixels = sctx.getImageData(0, 0, smallWidth, smallHeight).data;

  const scene: GeneratedScene = {
    width,
    height,
    canvas,
    dataUrl: smallCanvas.toDataURL("image/jpeg", 0.86),
    smallPixels,
    smallWidth,
    smallHeight,
    sceneRevision: `syn-${sceneKind}-${width}x${height}-${fnv1aHashSample(smallPixels)}`,
  };
  sceneCache.set(key, scene);
  return scene;
}

/**
 * 将用户上传的本地图片转为统一画布资源与轻量直方图缓冲
 */
export async function loadImageUrlAsScene(url: string): Promise<GeneratedScene> {
  const cached = sceneCache.get(url);
  if (cached) {
    // LRU 刷新访问顺序
    sceneCache.delete(url);
    sceneCache.set(url, cached);
    return cached;
  }

  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.crossOrigin = "anonymous";
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error("加载本地图片失败"));
    el.src = url;
  });

  const maxEdge = 2560;
  const scale = Math.min(1, maxEdge / Math.max(img.naturalWidth, img.naturalHeight));
  const width = Math.max(1, Math.round(img.naturalWidth * scale));
  const height = Math.max(1, Math.round(img.naturalHeight * scale));

  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d")!;
  ctx.drawImage(img, 0, 0, width, height);

  const smallWidth = 160;
  const smallHeight = Math.max(1, Math.round((height / width) * smallWidth));
  const smallCanvas = document.createElement("canvas");
  smallCanvas.width = smallWidth;
  smallCanvas.height = smallHeight;
  const sctx = smallCanvas.getContext("2d", { willReadFrequently: true })!;
  sctx.drawImage(canvas, 0, 0, smallWidth, smallHeight);
  const smallPixels = sctx.getImageData(0, 0, smallWidth, smallHeight).data;

  const scene: GeneratedScene = {
    width,
    height,
    canvas,
    dataUrl: smallCanvas.toDataURL("image/jpeg", 0.85),
    smallPixels,
    smallWidth,
    smallHeight,
    sceneRevision: `img-${++sceneRevisionCounter}-${width}x${height}-${fnv1aHashSample(smallPixels)}`,
  };
  sceneCache.set(url, scene);
  imageSceneKeys.add(url);
  if (imageSceneKeys.size > MAX_CACHED_IMAGE_SCENES) {
    for (const k of sceneCache.keys()) {
      if (imageSceneKeys.size <= MAX_CACHED_IMAGE_SCENES) break;
      if (imageSceneKeys.has(k)) {
        sceneCache.delete(k);
        imageSceneKeys.delete(k);
      }
    }
  }
  return scene;
}

const lutCache = new Map<LutPresetId, Uint8Array>();

/**
 * 程序化生成 17×17×17 RGBA8 3D LUT 数据（与 GPU 3D Texture 零拷贝绑定，支持 Identity-Residual 强度混合）
 */
export function buildProceduralLut3D(lutId: LutPresetId, size = 17): Uint8Array {
  const cached = lutCache.get(lutId);
  if (cached) return cached;

  const data = new Uint8Array(size * size * size * 4);
  const clamp01 = (v: number) => Math.max(0, Math.min(1, v));

  let ptr = 0;
  for (let bIdx = 0; bIdx < size; bIdx++) {
    const b0 = bIdx / (size - 1);
    for (let gIdx = 0; gIdx < size; gIdx++) {
      const g0 = gIdx / (size - 1);
      for (let rIdx = 0; rIdx < size; rIdx++) {
        const r0 = rIdx / (size - 1);
        let r = r0;
        let g = g0;
        let b = b0;
        const luma = 0.2126 * r0 + 0.7152 * g0 + 0.0722 * b0;

        if (lutId === "kodak-2383") {
          // 经典胶片：阴影微青蓝、高光暖金、温和 S 曲线
          const s = (x: number) => x + 0.07 * Math.sin(x * Math.PI * 2 - Math.PI);
          r = clamp01(s(r0) * 1.04 + 0.02 * luma);
          g = clamp01(s(g0) * 1.0 + 0.005);
          b = clamp01(s(b0) * 0.93 + 0.045 * (1 - luma));
        } else if (lutId === "classic-chrome") {
          // 富士 Classic Chrome：克制低饱和、硬朗明暗、天空微偏青
          const mixSat = 0.78;
          r = clamp01(luma + (r0 - luma) * mixSat + 0.015 * luma);
          g = clamp01(luma + (g0 - luma) * mixSat + 0.012 * (1 - luma));
          b = clamp01(luma + (b0 - luma) * mixSat * 0.95 + 0.02 * (1 - luma));
          const c = (x: number) => clamp01((x - 0.5) * 1.12 + 0.5);
          r = c(r);
          g = c(g);
          b = c(b);
        } else if (lutId === "alpine-dawn") {
          // 晨曦雪山：高光透暖晨光，暗部保持清冽通透蓝灰
          r = clamp01(r0 + 0.06 * Math.pow(luma, 1.4));
          g = clamp01(g0 + 0.025 * Math.pow(luma, 1.2) + 0.012 * (1 - luma));
          b = clamp01(b0 - 0.02 * luma + 0.055 * Math.pow(1 - luma, 1.5));
        } else if (lutId === "velvia-deep") {
          // 反转片浓郁风光
          r = clamp01(luma + (r0 - luma) * 1.24);
          g = clamp01(luma + (g0 - luma) * 1.22);
          b = clamp01(luma + (b0 - luma) * 1.28);
        } else if (lutId === "leica-mono") {
          // 高级黑白银盐反差
          const mono = clamp01(0.28 * r0 + 0.58 * g0 + 0.14 * b0);
          const tone = clamp01((mono - 0.5) * 1.26 + 0.5);
          r = tone;
          g = tone;
          b = clamp01(tone * 1.01);
        }

        data[ptr++] = Math.round(clamp01(r) * 255);
        data[ptr++] = Math.round(clamp01(g) * 255);
        data[ptr++] = Math.round(clamp01(b) * 255);
        data[ptr++] = 255;
      }
    }
  }
  lutCache.set(lutId, data);
  return data;
}
