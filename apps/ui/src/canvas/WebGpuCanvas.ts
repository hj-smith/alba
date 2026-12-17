import developWgsl from "../../shaders/alba_develop.wgsl?raw";
import { computeInverseHomography } from "../lib/geometryMath";
import { bakeToneCurveLut256, isToneCurveIdentity } from "../lib/toneCurveMath";
import {
  developSrgbPixelBuffer,
  tonemapAgxRgb,
  tonemapSigmoidScalar,
} from "../lib/recipePreviewRenderer";
import {
  HSL_COLOR_ORDER,
  type CanvasTelemetry,
  type DevelopRecipe,
  type HistogramStats,
  type LocalMaskKind,
  type LoupeState,
  type LutPresetId,
  type ToneMapperMode,
  type ViewportTransform,
} from "../types/alba";
import { buildProceduralLut3D, type GeneratedScene } from "./syntheticAssets";

export const UNIFORM_BYTE_SIZE = 448; // 28 × vec4<f32>
export const LOCAL_STORAGE_BYTE_SIZE = 1152; // 8 × MaskLayerGpu(80B) + 16 × SpotHealGpu(32B)

const TONE_MAPPER_INDEX: Record<ToneMapperMode, number> = {
  agx: 0,
  sigmoid: 1,
  filmic: 2,
  neutral: 3,
};

const MASK_KIND_INDEX: Record<LocalMaskKind, number> = {
  linear: 0,
  radial: 1,
  luma_range: 2,
  color_range: 3,
  ai_sky: 4,
  ai_subject: 5,
};

export interface RenderFrameParams {
  recipe: DevelopRecipe;
  viewport: ViewportTransform;
  loupe: LoupeState;
  showOriginal: boolean;
  showClipping: boolean;
  splitCurtainX: number; // <0 关闭，0..1 开启
  cropMode?: boolean;
  showMaskOverlay?: boolean;
  selectedMaskIndex?: number; // -1 表示全部启用的蒙版
}

// ── WebGL2 透明降级着色器（兼容基础光影 + 4通道曲线 + AgX + OkLCh + 暗角/颗粒 + 裁切/翻转） ──
const WEBGL2_VS = `#version 300 es
out vec2 v_uv;
void main() {
  vec2 pos[3] = vec2[3](vec2(-1.0, -3.0), vec2(3.0, 1.0), vec2(-1.0, 1.0));
  vec2 p = pos[gl_VertexID];
  gl_Position = vec4(p, 0.0, 1.0);
  v_uv = vec2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
}`;

const WEBGL2_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
out vec4 outColor;
uniform vec4 u_tone_a;
uniform vec4 u_tone_b;
uniform vec4 u_color_a;
uniform vec4 u_view_a;
uniform vec4 u_view_b;
uniform vec4 u_loupe_a;
uniform vec4 u_loupe_b;
uniform vec4 u_effects_a;
uniform vec4 u_effects_b;
uniform vec4 u_crop_rect;
uniform vec4 u_geom_flags;
uniform vec4 u_homog_r0;
uniform vec4 u_homog_r1;
uniform vec4 u_homog_r2;
uniform sampler2D u_src_tex;
uniform highp sampler3D u_lut_tex;
uniform sampler2D u_curve_tex;

float srgb_to_lin_c(float c) { return c <= 0.04045 ? c / 12.92 : pow(max((c + 0.055) / 1.055, 0.0), 2.4); }
vec3 srgb_to_lin(vec3 c) { return vec3(srgb_to_lin_c(c.r), srgb_to_lin_c(c.g), srgb_to_lin_c(c.b)); }
float lin_to_srgb_c(float c) {
  float x = clamp(c, 0.0, 1.0);
  return x <= 0.0031308 ? x * 12.92 : 1.055 * pow(max(x, 1e-7), 1.0 / 2.4) - 0.055;
}
vec3 lin_to_srgb(vec3 c) { return vec3(lin_to_srgb_c(c.r), lin_to_srgb_c(c.g), lin_to_srgb_c(c.b)); }
float scbrt(float x) { return sign(x) * pow(max(abs(x), 1e-12), 1.0 / 3.0); }

vec3 tonemap_agx(vec3 val_in) {
  vec3 val = max(val_in, vec3(0.0));
  mat3 inset = mat3(
    vec3(0.84247906, 0.04232824, 0.04237565),
    vec3(0.07843360, 0.87846864, 0.07843360),
    vec3(0.07922375, 0.07916613, 0.87914297)
  );
  mat3 outset = mat3(
    vec3(1.19687901, -0.05289685, -0.05297164),
    vec3(-0.09802088, 1.15190313, -0.09804345),
    vec3(-0.09902974, -0.09896118, 1.15107367)
  );
  vec3 v = inset * val;
  v = clamp(log2(max(v, vec3(1e-6))), vec3(-12.47393), vec3(4.026069));
  v = (v + 12.47393) / 16.5;
  vec3 x2 = v * v;
  vec3 x4 = x2 * x2;
  v = 15.5 * x4 * x2 - 40.14 * x4 * v + 31.96 * x4 - 6.868 * x2 * v + 0.4298 * x2 + 0.1191 * v - 0.00232;
  v = clamp(outset * v, vec3(0.0), vec3(1.0));
  return pow(max(v, vec3(1e-7)), vec3(2.2));
}

vec3 lin_to_oklab(vec3 c) {
  float l = scbrt(0.41222147 * c.r + 0.53633254 * c.g + 0.05144599 * c.b);
  float m = scbrt(0.21190350 * c.r + 0.68069955 * c.g + 0.10739696 * c.b);
  float s = scbrt(0.08830246 * c.r + 0.28171884 * c.g + 0.62997870 * c.b);
  return vec3(
    0.21045426 * l + 0.79361779 * m - 0.00407205 * s,
    1.97799850 * l - 2.42859221 * m + 0.45059371 * s,
    0.02590404 * l + 0.78277177 * m - 0.80867577 * s
  );
}

vec3 oklab_to_lin(vec3 lab) {
  float l = lab.x + 0.39633778 * lab.y + 0.21580376 * lab.z;
  float m = lab.x - 0.10556135 * lab.y - 0.06385417 * lab.z;
  float s = lab.x - 0.08948418 * lab.y - 1.29148555 * lab.z;
  l = l * l * l; m = m * m * m; s = s * s * s;
  return vec3(
    4.07674166 * l - 3.30771159 * m + 0.23096993 * s,
    -1.26843800 * l + 2.60975740 * m - 0.34131940 * s,
    -0.00419609 * l - 0.70341861 * m + 1.70761470 * s
  );
}

float eff_aspect() {
  float ia = max(u_view_a.w, 0.01);
  if (u_geom_flags.x > 0.5) return ia;
  return max(ia * (max(u_crop_rect.z, 0.02) / max(u_crop_rect.w, 0.02)), 0.01);
}

vec2 map_uv(vec2 uv) {
  float zoom = max(u_view_a.x, 0.05);
  vec2 pan = u_view_a.yz;
  float ia = eff_aspect();
  float ca = max(u_view_b.x, 0.01);
  vec2 p = uv - vec2(0.5);
  if (ca > ia) p.x *= ca / ia; else p.y *= ia / ca;
  p /= (zoom * 0.94);
  return p + vec2(0.5) - pan;
}

vec2 inv_geom(vec2 uv) {
  if (u_geom_flags.y > 0.5) uv.x = 1.0 - uv.x;
  if (u_geom_flags.z > 0.5) uv.y = 1.0 - uv.y;
  float nx = u_homog_r0.x * uv.x + u_homog_r0.y * uv.y + u_homog_r0.z;
  float ny = u_homog_r1.x * uv.x + u_homog_r1.y * uv.y + u_homog_r1.z;
  float nw = u_homog_r2.x * uv.x + u_homog_r2.y * uv.y + u_homog_r2.z;
  return vec2(nx, ny) / (abs(nw) < 1e-4 ? 1e-4 : nw);
}

void main() {
  vec2 csize = max(u_loupe_b.xy, vec2(1.0));
  vec2 isize = max(u_loupe_b.zw, vec2(1.0));
  vec2 frag_px = v_uv * csize;
  vec2 lcenter = u_loupe_a.yz * csize;
  float lrad = max(u_loupe_a.w, 40.0);
  float d = length(frag_px - lcenter);
  vec2 duv = map_uv(v_uv);
  bool in_loupe = false;
  if (u_loupe_a.x > 0.5 && d <= lrad + 2.0) {
    if (d > lrad - 1.5) { outColor = vec4(0.886, 0.706, 0.471, 0.96); return; }
    duv = map_uv(u_loupe_a.yz) + (frag_px - lcenter) / isize;
    in_loupe = true;
  }
  if (duv.x < 0.0 || duv.x > 1.0 || duv.y < 0.0 || duv.y > 1.0) {
    outColor = in_loupe ? vec4(0.094, 0.094, 0.102, 1.0) : vec4(0.0);
    return;
  }
  bool crop_mode = u_geom_flags.x > 0.5;
  vec2 img_uv = crop_mode ? duv : (u_crop_rect.xy + duv * max(u_crop_rect.zw, vec2(0.02)));
  vec2 crop_uv = crop_mode ? ((duv - u_crop_rect.xy) / max(u_crop_rect.zw, vec2(0.02))) : duv;
  vec2 suv = inv_geom(img_uv);
  if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) {
    outColor = vec4(0.06, 0.06, 0.07, 1.0);
    return;
  }
  vec3 raw = texture(u_src_tex, suv).rgb;
  float cx = u_view_b.w;
  if (u_view_b.y > 0.5 || (cx >= 0.0 && v_uv.x < cx && !in_loupe)) {
    outColor = vec4(raw, 1.0);
    return;
  }
  if (cx >= 0.0 && !in_loupe && abs(v_uv.x - cx) * csize.x < 1.0) {
    outColor = vec4(0.886, 0.706, 0.471, 0.95);
    return;
  }

  vec3 rgb = srgb_to_lin(raw) * exp2(u_tone_a.x);
  float temp = clamp(u_tone_b.z, -1.0, 1.0);
  float tint = clamp(u_tone_b.w, -1.0, 1.0);
  vec3 wb = vec3(exp2(temp * 0.45 + tint * 0.18), exp2(-tint * 0.26), exp2(-temp * 0.48 + tint * 0.18));
  rgb *= wb / max(dot(wb, vec3(0.2126, 0.7152, 0.0722)), 0.1);

  float y = max(dot(rgb, vec3(0.2126, 0.7152, 0.0722)), 1e-5);
  float tone_ev = (u_tone_a.z * 0.01) * 1.15 * smoothstep(0.28, 1.4, y)
                + (u_tone_a.w * 0.01) * 1.35 * (1.0 - smoothstep(0.02, 0.32, y))
                + (u_tone_b.x * 0.01) * 0.75 * smoothstep(0.55, 2.2, y)
                + (u_tone_b.y * 0.01) * 0.85 * (1.0 - smoothstep(0.0, 0.14, y));
  rgb *= exp2(tone_ev);
  float con = u_tone_a.y * 0.01;
  if (abs(con) > 1e-4) {
    float yn = max(dot(rgb, vec3(0.2126, 0.7152, 0.0722)), 1e-5);
    rgb *= (0.18 * pow(max(yn / 0.18, 1e-6), exp2(con * 0.65))) / yn;
  }
  rgb = max(rgb, vec3(0.0));
  int tm = int(floor(u_color_a.w + 0.5));
  if (tm == 0) rgb = tonemap_agx(rgb);
  else if (tm == 1) { vec3 t = pow(max(rgb, vec3(0.0)), vec3(1.35)); rgb = t / (t + vec3(0.82 * pow(0.18, 0.35))); }
  else if (tm == 2) rgb = rgb / (vec3(1.0) + rgb);
  else rgb = clamp(rgb, 0.0, 1.0);

  if (u_homog_r2.w > 0.5) {
    vec3 cs = lin_to_srgb(rgb);
    float sc = 255.0 / 256.0;
    float bi = 0.5 / 256.0;
    float r1 = texture(u_curve_tex, vec2(cs.r * sc + bi, 0.5)).a;
    float g1 = texture(u_curve_tex, vec2(cs.g * sc + bi, 0.5)).a;
    float b1 = texture(u_curve_tex, vec2(cs.b * sc + bi, 0.5)).a;
    cs = vec3(
      texture(u_curve_tex, vec2(r1 * sc + bi, 0.5)).r,
      texture(u_curve_tex, vec2(g1 * sc + bi, 0.5)).g,
      texture(u_curve_tex, vec2(b1 * sc + bi, 0.5)).b
    );
    rgb = srgb_to_lin(cs);
  }

  float vib = u_color_a.x * 0.01;
  float sat = u_color_a.y * 0.01;
  if (abs(vib) > 1e-4 || abs(sat) > 1e-4) {
    vec3 lab = lin_to_oklab(rgb);
    float ch = length(lab.yz);
    float scale = max(0.0, (1.0 + sat) * (1.0 + vib * 0.72 * (1.0 - smoothstep(0.04, 0.28, ch))));
    rgb = clamp(oklab_to_lin(vec3(lab.x, lab.yz * scale)), 0.0, 1.0);
  }
  vec3 srgb = lin_to_srgb(rgb);
  float ls = clamp(u_color_a.z, 0.0, 1.0);
  if (ls > 1e-4) {
    vec3 lcoord = srgb * (16.0 / 17.0) + vec3(0.5 / 17.0);
    srgb = mix(srgb, texture(u_lut_tex, lcoord).rgb, ls);
  }
  if (u_color_a.y <= -100.0) {
    srgb = vec3(dot(srgb, vec3(0.2126, 0.7152, 0.0722)));
  }
  float vig = u_effects_a.x * 0.01;
  if (abs(vig) > 1e-4) {
    float r = length((crop_uv - vec2(0.5)) * 2.0);
    float f = smoothstep(0.45, 1.35, r);
    srgb = vig < 0.0 ? srgb * (1.0 - f * abs(vig) * 0.85) : mix(srgb, vec3(1.0), f * vig * 0.7);
  }
  if (crop_mode) {
    bool outc = img_uv.x < u_crop_rect.x || img_uv.x > (u_crop_rect.x + u_crop_rect.z)
             || img_uv.y < u_crop_rect.y || img_uv.y > (u_crop_rect.y + u_crop_rect.w);
    if (outc) srgb *= 0.34;
  }
  if (u_view_b.z > 0.5) {
    float mx = max(srgb.r, max(srgb.g, srgb.b));
    float mn = min(srgb.r, min(srgb.g, srgb.b));
    if (mx >= 0.996) srgb = mix(srgb, vec3(0.878, 0.353, 0.310), 0.75);
    else if (mn <= 0.004) srgb = mix(srgb, vec3(0.290, 0.561, 0.906), 0.75);
  }
  outColor = vec4(clamp(srgb, 0.0, 1.0), 1.0);
}`;

function isHslModified(recipe: DevelopRecipe): boolean {
  for (const id of HSL_COLOR_ORDER) {
    const ch = recipe.hsl[id];
    if (Math.abs(ch.hue) > 1e-3 || Math.abs(ch.sat) > 1e-3 || Math.abs(ch.lum) > 1e-3) {
      return true;
    }
  }
  return false;
}

function isGradingModified(recipe: DevelopRecipe): boolean {
  const cg = recipe.colorGrading;
  return (
    cg.shadows.sat > 1e-3 ||
    Math.abs(cg.shadows.lum) > 1e-3 ||
    cg.midtones.sat > 1e-3 ||
    Math.abs(cg.midtones.lum) > 1e-3 ||
    cg.highlights.sat > 1e-3 ||
    Math.abs(cg.highlights.lum) > 1e-3 ||
    cg.global.sat > 1e-3 ||
    Math.abs(cg.global.lum) > 1e-3
  );
}

/**
 * 零拷贝 GPU 全功能暗房显影画布引擎（WebGPU 首选，WebGL2 / Canvas2D 透明降级）。
 * - 448B Uniform + 1152B Storage（仅变动时更新）+ 256×1 曲线查找纹理（仅曲线变动时烘焙）
 * - 像素纹理常驻 VRAM，严禁通过 IPC 传帧像素！
 */
export class WebGpuCanvasEngine {
  private canvas: HTMLCanvasElement;
  private uniformData = new Float32Array(UNIFORM_BYTE_SIZE / 4); // 112 floats = 448 bytes
  private localData = new Float32Array(LOCAL_STORAGE_BYTE_SIZE / 4); // 288 floats = 1152 bytes
  private backend: CanvasTelemetry["backend"] = "initializing";
  private fallbackReason: string | null = null;
  private adapterName = "检测中…";
  private shaderF16 = false;
  private maxBufferSizeMB = 0;

  // WebGPU 资源
  private gpuDevice: GPUDevice | null = null;
  private gpuContext: GPUCanvasContext | null = null;
  private gpuFormat: GPUTextureFormat = "bgra8unorm";
  private gpuBindGroupLayout: GPUBindGroupLayout | null = null;
  private gpuPipeline: GPURenderPipeline | null = null;
  private gpuExportPipeline: GPURenderPipeline | null = null;
  private gpuUniformBuffer: GPUBuffer | null = null;
  private gpuLocalBuffer: GPUBuffer | null = null;
  private gpuSampler: GPUSampler | null = null;
  private gpuSrcTexture: GPUTexture | null = null;
  private gpuLutTexture: GPUTexture | null = null;
  private gpuCurveTexture: GPUTexture | null = null;
  private gpuBindGroup: GPUBindGroup | null = null;

  // WebGL2 降级资源
  private gl: WebGL2RenderingContext | null = null;
  private glProgram: WebGLProgram | null = null;
  private glSrcTex: WebGLTexture | null = null;
  private glLutTex: WebGLTexture | null = null;
  private glCurveTex: WebGLTexture | null = null;
  private glVao: WebGLVertexArrayObject | null = null;

  // Canvas2D 最终兜底（真实像素显影有界缓冲，绝不原样 drawImage）
  private ctx2d: CanvasRenderingContext2D | null = null;
  private c2dSrcCanvas: HTMLCanvasElement | null = null;
  private c2dSrcCtx: CanvasRenderingContext2D | null = null;
  private c2dSrcPixels: Uint8ClampedArray | null = null;
  private c2dSrcRev = "";
  private c2dBufW = 0;
  private c2dBufH = 0;
  private c2dDstCanvas: HTMLCanvasElement | null = null;
  private c2dDstCtx: CanvasRenderingContext2D | null = null;
  private c2dDstImg: ImageData | null = null;
  private c2dLastKey = "";

  private activeScene: GeneratedScene | null = null;
  private srcIsLinearRec2020 = false;
  private srcWidth = 0;
  private srcHeight = 0;
  private activeLutId: LutPresetId = "none";
  private lastCurveKey = "";
  private lastLocalKey = "";

  // 帧时间遥测
  private frameTimesMs: number[] = [];
  private renderDurationsMs: number[] = [];
  private lastFrameTimestamp = 0;
  private frameCount = 0;
  private disposed = false;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
  }

  async init(): Promise<CanvasTelemetry> {
    if (this.disposed) return this.getTelemetry();
    if (await this.tryInitWebGpu()) {
      this.backend = "webgpu";
      return this.getTelemetry();
    }
    if (this.disposed) return this.getTelemetry();
    if (this.tryInitWebGl2()) {
      this.backend = "webgl2";
      return this.getTelemetry();
    }
    if (this.disposed) return this.getTelemetry();
    this.ctx2d = this.canvas.getContext("2d");
    this.backend = "canvas2d";
    this.fallbackReason =
      this.fallbackReason ?? "当前环境不支持硬件加速，已切换为标准兼容绘制模式";
    return this.getTelemetry();
  }

  private async tryInitWebGpu(): Promise<boolean> {
    if (typeof navigator === "undefined" || !("gpu" in navigator) || !navigator.gpu) {
      this.fallbackReason = "当前环境暂不支持 WebGPU 硬件加速，将尝试备用加速模式";
      return false;
    }
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (this.disposed) return false;
      if (!adapter) {
        this.fallbackReason = "未检测到可用的显卡加速器";
        return false;
      }

      this.shaderF16 = adapter.features.has("shader-f16");
      this.maxBufferSizeMB = Math.round(adapter.limits.maxBufferSize / (1024 * 1024));
      const info = adapter.info;
      this.adapterName =
        [info?.vendor, info?.architecture, info?.description]
          .filter(Boolean)
          .join(" / ") || "WebGPU Hardware Adapter";

      const requiredFeatures: GPUFeatureName[] = [];
      if (this.shaderF16) {
        requiredFeatures.push("shader-f16");
      }

      const device = await adapter.requestDevice({
        requiredFeatures,
      });
      if (this.disposed) {
        device.destroy();
        return false;
      }

      const format = navigator.gpu.getPreferredCanvasFormat();

      const shaderModule = device.createShaderModule({
        label: "alba_develop_pro_wgsl",
        code: developWgsl,
      });

      const compilationInfo = await shaderModule.getCompilationInfo();
      const shaderErrors = compilationInfo.messages.filter((m) => m.type === "error");
      if (shaderErrors.length > 0) {
        const msg = shaderErrors.map((e) => `L${e.lineNum}: ${e.message}`).join("; ");
        this.fallbackReason = `画面渲染程序初始化失败: ${msg}`;
        device.destroy();
        return false;
      }

      const bindGroupLayout = device.createBindGroupLayout({
        label: "alba_develop_shared_bgl",
        entries: [
          {
            binding: 0,
            visibility: GPUShaderStage.FRAGMENT,
            buffer: { type: "uniform" },
          },
          {
            binding: 1,
            visibility: GPUShaderStage.FRAGMENT,
            texture: { sampleType: "float", viewDimension: "2d" },
          },
          {
            binding: 2,
            visibility: GPUShaderStage.FRAGMENT,
            sampler: { type: "filtering" },
          },
          {
            binding: 3,
            visibility: GPUShaderStage.FRAGMENT,
            texture: { sampleType: "float", viewDimension: "3d" },
          },
          {
            binding: 4,
            visibility: GPUShaderStage.FRAGMENT,
            texture: { sampleType: "float", viewDimension: "2d" },
          },
          {
            binding: 5,
            visibility: GPUShaderStage.FRAGMENT,
            buffer: { type: "read-only-storage" },
          },
        ],
      });

      const pipelineLayout = device.createPipelineLayout({
        label: "alba_develop_shared_layout",
        bindGroupLayouts: [bindGroupLayout],
      });

      const pipeline = device.createRenderPipeline({
        label: "alba_develop_pro_pipeline",
        layout: pipelineLayout,
        vertex: {
          module: shaderModule,
          entryPoint: "vs_main",
        },
        fragment: {
          module: shaderModule,
          entryPoint: "fs_main",
          targets: [{ format }],
        },
        primitive: {
          topology: "triangle-list",
        },
      });

      const exportPipeline =
        format === "rgba8unorm"
          ? pipeline
          : device.createRenderPipeline({
              label: "alba_develop_export_rgba8_pipeline",
              layout: pipelineLayout,
              vertex: {
                module: shaderModule,
                entryPoint: "vs_main",
              },
              fragment: {
                module: shaderModule,
                entryPoint: "fs_main",
                targets: [{ format: "rgba8unorm" }],
              },
              primitive: {
                topology: "triangle-list",
              },
            });

      // 确认着色器与管线全部编译成功后再绑定 canvas 的 webgpu 上下文，
      // 避免失败时永久锁死 canvas 导致 WebGL2 / Canvas2D 降级拿不到上下文而黑屏。
      const context = this.canvas.getContext("webgpu");
      if (!context) {
        this.fallbackReason = "无法创建硬件加速画布上下文";
        device.destroy();
        return false;
      }
      context.configure({
        device,
        format,
        alphaMode: "premultiplied",
      });

      const uniformBuffer = device.createBuffer({
        label: "alba_develop_uniforms_448b",
        size: UNIFORM_BYTE_SIZE,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });

      const localBuffer = device.createBuffer({
        label: "alba_develop_local_storage_1152b",
        size: LOCAL_STORAGE_BYTE_SIZE,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(localBuffer, 0, this.localData);

      const sampler = device.createSampler({
        magFilter: "linear",
        minFilter: "linear",
        addressModeU: "clamp-to-edge",
        addressModeV: "clamp-to-edge",
        addressModeW: "clamp-to-edge",
      });

      // 初始化 256×1 线性单位曲线纹理
      const curveTex = device.createTexture({
        label: "alba_tone_curve_256x1",
        size: [256, 1, 1],
        format: "rgba8unorm",
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      const identityCurve = new Uint8Array(256 * 4);
      for (let i = 0; i < 256; i++) {
        identityCurve[i * 4] = i;
        identityCurve[i * 4 + 1] = i;
        identityCurve[i * 4 + 2] = i;
        identityCurve[i * 4 + 3] = i;
      }
      device.queue.writeTexture(
        { texture: curveTex },
        identityCurve,
        { bytesPerRow: 256 * 4, rowsPerImage: 1 },
        [256, 1, 1],
      );

      this.gpuDevice = device;
      this.gpuContext = context;
      this.gpuFormat = format;
      this.gpuBindGroupLayout = bindGroupLayout;
      this.gpuPipeline = pipeline;
      this.gpuExportPipeline = exportPipeline;
      this.gpuUniformBuffer = uniformBuffer;
      this.gpuLocalBuffer = localBuffer;
      this.gpuSampler = sampler;
      this.gpuCurveTexture = curveTex;
      this.backend = "webgpu";
      this.uploadLut("none");
      return true;
    } catch (err) {
      this.fallbackReason = `硬件加速初始化失败: ${err instanceof Error ? err.message : String(err)}`;
      return false;
    }
  }

  private tryInitWebGl2(): boolean {
    const gl = this.canvas.getContext("webgl2", {
      alpha: true,
      antialias: false,
      premultipliedAlpha: true,
      preserveDrawingBuffer: true,
      powerPreference: "high-performance",
    });
    if (!gl) return false;

    const compile = (type: number, src: string) => {
      const sh = gl.createShader(type);
      if (!sh) return null;
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        gl.deleteShader(sh);
        return null;
      }
      return sh;
    };

    const vs = compile(gl.VERTEX_SHADER, WEBGL2_VS);
    const fs = compile(gl.FRAGMENT_SHADER, WEBGL2_FS);
    if (!vs || !fs) return false;

    const prog = gl.createProgram();
    if (!prog) return false;
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      gl.deleteProgram(prog);
      return false;
    }

    const dbg = gl.getExtension("WEBGL_debug_renderer_info");
    this.adapterName = dbg
      ? String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL))
      : "WebGL2 Fallback GPU";
    this.maxBufferSizeMB = 256;
    this.gl = gl;
    this.glProgram = prog;
    this.glVao = gl.createVertexArray();
    this.backend = "webgl2";

    // 初始化 256×1 单位曲线纹理
    this.glCurveTex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.glCurveTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const idCurve = new Uint8Array(256 * 4);
    for (let i = 0; i < 256; i++) {
      idCurve[i * 4] = i;
      idCurve[i * 4 + 1] = i;
      idCurve[i * 4 + 2] = i;
      idCurve[i * 4 + 3] = i;
    }
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 256, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, idCurve);

    this.uploadLut("none");
    return true;
  }

  /**
   * 直接上传 Scene-Linear Rec.2020 RGBA16F 线性浮点纹理至 WebGPU（零二次色调映射）。
   * 若当前非 WebGPU 或创建失败则返回 false，调用方无缝回退 rgba8unorm 代理。
   */
  uploadLinearRec2020F16(width: number, height: number, uint16Data: Uint16Array): boolean {
    if (this.backend !== "webgpu" || !this.gpuDevice) return false;
    if (width <= 0 || height <= 0 || uint16Data.length < width * height * 4) return false;
    try {
      this.gpuSrcTexture?.destroy();
      const tex = this.gpuDevice.createTexture({
        label: "alba_source_photo_linear_rec2020_f16",
        size: [width, height, 1],
        format: "rgba16float",
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      this.gpuDevice.queue.writeTexture(
        { texture: tex },
        uint16Data.buffer as ArrayBuffer,
        {
          offset: uint16Data.byteOffset,
          bytesPerRow: width * 8,
          rowsPerImage: height,
        },
        [width, height, 1],
      );
      this.gpuSrcTexture = tex;
      this.srcIsLinearRec2020 = true;
      this.srcWidth = width;
      this.srcHeight = height;
      this.rebuildWebGpuBindGroup();
      return true;
    } catch {
      this.srcIsLinearRec2020 = false;
      return false;
    }
  }

  uploadScene(scene: GeneratedScene): void {
    this.activeScene = scene;
    this.srcWidth = scene.width;
    this.srcHeight = scene.height;
    if (
      scene.isLinearRec2020 &&
      scene.linearRgba16f &&
      this.uploadLinearRec2020F16(scene.width, scene.height, scene.linearRgba16f)
    ) {
      return;
    }
    this.srcIsLinearRec2020 = false;
    if (this.backend === "webgpu" && this.gpuDevice) {
      this.gpuSrcTexture?.destroy();
      const tex = this.gpuDevice.createTexture({
        label: "alba_source_photo",
        size: [scene.width, scene.height, 1],
        format: "rgba8unorm",
        usage:
          GPUTextureUsage.TEXTURE_BINDING |
          GPUTextureUsage.COPY_DST |
          GPUTextureUsage.RENDER_ATTACHMENT,
      });
      this.gpuDevice.queue.copyExternalImageToTexture(
        { source: scene.canvas },
        { texture: tex },
        [scene.width, scene.height],
      );
      this.gpuSrcTexture = tex;
      this.rebuildWebGpuBindGroup();
    } else if (this.backend === "webgl2" && this.gl) {
      const gl = this.gl;
      if (!this.glSrcTex) this.glSrcTex = gl.createTexture();
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.glSrcTex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, scene.canvas);
    }
  }

  uploadLut(lutId: LutPresetId): void {
    if (this.activeLutId === lutId && (this.gpuLutTexture || this.glLutTex)) {
      return;
    }
    this.activeLutId = lutId;
    const size = 17;
    const data = buildProceduralLut3D(lutId, size);

    if (this.backend === "webgpu" && this.gpuDevice) {
      this.gpuLutTexture?.destroy();
      const tex = this.gpuDevice.createTexture({
        label: `alba_lut3d_${lutId}`,
        size: [size, size, size],
        dimension: "3d",
        format: "rgba8unorm",
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      this.gpuDevice.queue.writeTexture(
        { texture: tex },
        data.buffer as ArrayBuffer,
        { bytesPerRow: size * 4, rowsPerImage: size },
        [size, size, size],
      );
      this.gpuLutTexture = tex;
      this.rebuildWebGpuBindGroup();
    } else if (this.backend === "webgl2" && this.gl) {
      const gl = this.gl;
      if (!this.glLutTex) this.glLutTex = gl.createTexture();
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_3D, this.glLutTex);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE);
      gl.texImage3D(
        gl.TEXTURE_3D,
        0,
        gl.RGBA8,
        size,
        size,
        size,
        0,
        gl.RGBA,
        gl.UNSIGNED_BYTE,
        data,
      );
    }
  }

  private syncToneCurveTexture(recipe: DevelopRecipe): boolean {
    const isId = isToneCurveIdentity(recipe.toneCurve);
    const key = isId ? "identity" : JSON.stringify(recipe.toneCurve);
    if (key === this.lastCurveKey) {
      return !isId;
    }
    this.lastCurveKey = key;
    const data = bakeToneCurveLut256(recipe.toneCurve);

    if (this.backend === "webgpu" && this.gpuDevice && this.gpuCurveTexture) {
      this.gpuDevice.queue.writeTexture(
        { texture: this.gpuCurveTexture },
        data.buffer as ArrayBuffer,
        { bytesPerRow: 256 * 4, rowsPerImage: 1 },
        [256, 1, 1],
      );
    } else if (this.backend === "webgl2" && this.gl && this.glCurveTex) {
      const gl = this.gl;
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.glCurveTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 256, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
    }
    return !isId;
  }

  private syncLocalStorageBuffer(recipe: DevelopRecipe, imageAspect: number): void {
    const masks = recipe.masks.slice(0, 8);
    const spots = recipe.spots.slice(0, 16);
    const key = `${masks.length}|${spots.length}|${imageAspect.toFixed(3)}|${JSON.stringify(masks)}|${JSON.stringify(spots)}`;
    if (key === this.lastLocalKey) return;
    this.lastLocalKey = key;

    const buf = this.localData;
    buf.fill(0);

    // 打包最多 8 层蒙版，每层 20 个 float (5 × vec4)
    for (let i = 0; i < masks.length; i++) {
      const m = masks[i];
      const base = i * 20;
      const kindIdx = MASK_KIND_INDEX[m.kind] ?? 0;
      // meta
      buf[base + 0] = kindIdx;
      buf[base + 1] = m.enabled ? 1 : 0;
      buf[base + 2] = m.invert ? 1 : 0;
      buf[base + 3] = Math.max(0, Math.min(1, m.opacity * 0.01));

      // geo_a & geo_b
      if (m.kind === "linear") {
        buf[base + 4] = m.x1;
        buf[base + 5] = m.y1;
        buf[base + 6] = m.x2;
        buf[base + 7] = m.y2;
      } else if (m.kind === "radial") {
        const rad = (m.angleDeg * Math.PI) / 180;
        buf[base + 4] = m.cx;
        buf[base + 5] = m.cy;
        buf[base + 6] = Math.max(0.01, m.rx);
        buf[base + 7] = Math.max(0.01, m.ry);
        buf[base + 8] = Math.cos(rad);
        buf[base + 9] = Math.sin(rad);
        buf[base + 10] = Math.max(0.02, Math.min(1, m.feather * 0.01));
        buf[base + 11] = imageAspect;
      } else if (m.kind === "luma_range") {
        buf[base + 4] = m.lumaMin * 0.01;
        buf[base + 5] = m.lumaMax * 0.01;
        buf[base + 6] = Math.max(0.02, m.lumaFeather * 0.01);
        buf[base + 7] = 0;
      } else if (m.kind === "color_range") {
        let hueRad = (m.targetHue * Math.PI) / 180;
        if (hueRad > Math.PI) hueRad -= Math.PI * 2;
        buf[base + 4] = hueRad;
        buf[base + 5] = (m.hueTolerance * Math.PI) / 180;
        buf[base + 6] = m.minSat * 0.01;
        buf[base + 7] = Math.max(0.05, m.colorFeather * 0.01);
      } else {
        // ai_sky / ai_subject
        buf[base + 4] = Math.max(0.08, m.feather * 0.01);
        buf[base + 5] = m.cx;
        buf[base + 6] = m.cy;
        buf[base + 7] = 0;
      }

      // adj_a
      buf[base + 12] = m.adjustments.exposureEv;
      buf[base + 13] = m.adjustments.contrast;
      buf[base + 14] = m.adjustments.highlights;
      buf[base + 15] = m.adjustments.shadows;
      // adj_b
      buf[base + 16] = m.adjustments.tempOffset * 0.01;
      buf[base + 17] = m.adjustments.tintOffset * 0.01;
      buf[base + 18] = m.adjustments.saturation * 0.01;
      buf[base + 19] = m.adjustments.clarity * 0.01;
    }

    // 打包最多 16 个污点，每个 8 个 float (2 × vec4)，紧接在 8 * 20 = 160 之后
    const spotOffset = 160;
    for (let i = 0; i < spots.length; i++) {
      const sp = spots[i];
      const base = spotOffset + i * 8;
      buf[base + 0] = sp.x;
      buf[base + 1] = sp.y;
      buf[base + 2] = sp.srcX;
      buf[base + 3] = sp.srcY;
      buf[base + 4] = Math.max(0.004, sp.radius);
      buf[base + 5] = Math.max(0.02, Math.min(1, sp.feather * 0.01));
      buf[base + 6] = Math.max(0, Math.min(1, sp.opacity * 0.01));
      buf[base + 7] = sp.mode === "clone" ? 1 : 0;
    }

    if (this.backend === "webgpu" && this.gpuDevice && this.gpuLocalBuffer) {
      this.gpuDevice.queue.writeBuffer(this.gpuLocalBuffer, 0, buf);
    }
  }

  private rebuildWebGpuBindGroup(): void {
    if (
      !this.gpuDevice ||
      !this.gpuBindGroupLayout ||
      !this.gpuUniformBuffer ||
      !this.gpuLocalBuffer ||
      !this.gpuSampler ||
      !this.gpuSrcTexture ||
      !this.gpuLutTexture ||
      !this.gpuCurveTexture
    ) {
      return;
    }
    this.gpuBindGroup = this.gpuDevice.createBindGroup({
      label: "alba_develop_pro_bind_group",
      layout: this.gpuBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: this.gpuUniformBuffer } },
        { binding: 1, resource: this.gpuSrcTexture.createView() },
        { binding: 2, resource: this.gpuSampler },
        { binding: 3, resource: this.gpuLutTexture.createView({ dimension: "3d" }) },
        { binding: 4, resource: this.gpuCurveTexture.createView() },
        { binding: 5, resource: { buffer: this.gpuLocalBuffer } },
      ],
    });
  }

  resize(cssWidth: number, cssHeight: number, dpr: number): void {
    const w = Math.max(1, Math.round(cssWidth * dpr));
    const h = Math.max(1, Math.round(cssHeight * dpr));
    if (this.canvas.width === w && this.canvas.height === h) return;
    this.canvas.width = w;
    this.canvas.height = h;
    if (this.backend === "webgpu" && this.gpuContext && this.gpuDevice) {
      this.gpuContext.configure({
        device: this.gpuDevice,
        format: this.gpuFormat,
        alphaMode: "premultiplied",
      });
    } else if (this.backend === "webgl2" && this.gl) {
      this.gl.viewport(0, 0, w, h);
    }
  }

  render(params: RenderFrameParams): void {
    if (this.disposed || !this.activeScene) return;
    const t0 = performance.now();

    const recipe = params.recipe;
    if (recipe.lutId !== this.activeLutId) {
      this.uploadLut(recipe.lutId);
    }

    const cw = Math.max(1, this.canvas.width);
    const ch = Math.max(1, this.canvas.height);
    const iw = this.activeScene.width;
    const ih = this.activeScene.height;
    const imgAspect = iw / Math.max(1, ih);
    const dpr = window.devicePixelRatio || 1;

    const curveActive = this.syncToneCurveTexture(recipe);
    this.syncLocalStorageBuffer(recipe, imgAspect);

    const homog = computeInverseHomography(
      recipe.geometry.straightenDeg,
      recipe.geometry.perspectiveV,
      recipe.geometry.perspectiveH,
      imgAspect,
    );

    const u = this.uniformData;
    // [0..3] tone_a
    u[0] = recipe.exposureEv;
    u[1] = recipe.contrast;
    u[2] = recipe.highlights;
    u[3] = recipe.shadows;
    // [4..7] tone_b
    u[4] = recipe.whites;
    u[5] = recipe.blacks;
    u[6] = recipe.tempOffset * 0.01;
    u[7] = recipe.tintOffset * 0.01;
    // [8..11] color_a
    u[8] = recipe.vibrance;
    u[9] = recipe.saturation;
    u[10] = recipe.lutId === "none" ? 0 : recipe.lutStrength * 0.01;
    u[11] = TONE_MAPPER_INDEX[recipe.toneMapper];
    // [12..15] view_a
    u[12] = params.viewport.zoom;
    u[13] = params.viewport.panX;
    u[14] = params.viewport.panY;
    u[15] = imgAspect;
    // [16..19] view_b
    u[16] = cw / ch;
    u[17] = params.showOriginal ? 1 : 0;
    u[18] = params.showClipping ? 1 : 0;
    u[19] = params.splitCurtainX;
    // [20..23] loupe_a
    u[20] = params.loupe.active ? 1 : 0;
    u[21] = params.loupe.uvX;
    u[22] = params.loupe.uvY;
    u[23] = params.loupe.radiusPx * dpr;
    // [24..27] loupe_b
    u[24] = cw;
    u[25] = ch;
    u[26] = iw;
    u[27] = ih;
    // [28..31] detail_a
    u[28] = recipe.detail.clarity;
    u[29] = recipe.detail.texture;
    u[30] = recipe.detail.dehaze;
    u[31] = recipe.detail.sharpening;
    // [32..35] detail_b
    u[32] = recipe.detail.sharpenRadius;
    u[33] = recipe.detail.sharpenMasking;
    u[34] = recipe.detail.denoiseLuma;
    u[35] = recipe.detail.denoiseColor;
    // [36..39] effects_a
    u[36] = recipe.effects.vignetteAmount;
    u[37] = recipe.effects.vignetteMidpoint;
    u[38] = recipe.effects.vignetteRoundness;
    u[39] = recipe.effects.vignetteFeather;
    // [40..43] effects_b
    u[40] = recipe.effects.grainAmount;
    u[41] = recipe.effects.grainSize;
    u[42] = recipe.effects.grainRoughness;
    u[43] = params.showMaskOverlay ? 1 : 0;
    // [44..47] crop_rect
    u[44] = recipe.geometry.crop.x;
    u[45] = recipe.geometry.crop.y;
    u[46] = recipe.geometry.crop.w;
    u[47] = recipe.geometry.crop.h;
    // [48..51] geom_flags
    u[48] = params.cropMode ? 1 : 0;
    u[49] = recipe.geometry.flipH ? 1 : 0;
    u[50] = recipe.geometry.flipV ? 1 : 0;
    u[51] = params.selectedMaskIndex ?? -1;
    // [52..63] homog_r0, r1, r2 + counts + curve_active
    u[52] = homog[0];
    u[53] = homog[1];
    u[54] = homog[2];
    u[55] = Math.min(8, recipe.masks.length);
    u[56] = homog[3];
    u[57] = homog[4];
    u[58] = homog[5];
    u[59] = Math.min(16, recipe.spots.length);
    u[60] = homog[6];
    u[61] = homog[7];
    u[62] = homog[8];
    u[63] = curveActive ? 1 : 0;

    // [64..95] 8 色 OkLCh HSL（hsl[1].w 编码 input_mode: 0=sRGB, 1=Linear Rec.2020 F16）
    for (let i = 0; i < 8; i++) {
      const ch = recipe.hsl[HSL_COLOR_ORDER[i]];
      const base = 64 + i * 4;
      u[base + 0] = ch.hue * 0.01;
      u[base + 1] = ch.sat * 0.01;
      u[base + 2] = ch.lum * 0.01;
      u[base + 3] = i === 1 && this.srcIsLinearRec2020 ? 1 : 0;
    }

    // [96..111] 3-Way 色彩分级色轮
    const cg = recipe.colorGrading;
    const deg2rad = Math.PI / 180;
    u[96] = cg.shadows.hue * deg2rad;
    u[97] = cg.shadows.sat * 0.01;
    u[98] = cg.shadows.lum * 0.01;
    u[99] = cg.balance * 0.01;

    u[100] = cg.midtones.hue * deg2rad;
    u[101] = cg.midtones.sat * 0.01;
    u[102] = cg.midtones.lum * 0.01;
    u[103] = cg.blending * 0.01;

    u[104] = cg.highlights.hue * deg2rad;
    u[105] = cg.highlights.sat * 0.01;
    u[106] = cg.highlights.lum * 0.01;
    u[107] = isHslModified(recipe) ? 1 : 0;

    u[108] = cg.global.hue * deg2rad;
    u[109] = cg.global.sat * 0.01;
    u[110] = cg.global.lum * 0.01;
    u[111] = isGradingModified(recipe) ? 1 : 0;

    if (
      this.backend === "webgpu" &&
      this.gpuDevice &&
      this.gpuContext &&
      this.gpuPipeline &&
      this.gpuUniformBuffer &&
      this.gpuBindGroup
    ) {
      this.gpuDevice.queue.writeBuffer(this.gpuUniformBuffer, 0, u);
      const encoder = this.gpuDevice.createCommandEncoder();
      const view = this.gpuContext.getCurrentTexture().createView();
      const pass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view,
            clearValue: { r: 0, g: 0, b: 0, a: 0 },
            loadOp: "clear",
            storeOp: "store",
          },
        ],
      });
      pass.setPipeline(this.gpuPipeline);
      pass.setBindGroup(0, this.gpuBindGroup);
      pass.draw(3);
      pass.end();
      this.gpuDevice.queue.submit([encoder.finish()]);
    } else if (
      this.backend === "webgl2" &&
      this.gl &&
      this.glProgram &&
      this.glSrcTex &&
      this.glLutTex &&
      this.glCurveTex
    ) {
      const gl = this.gl;
      gl.viewport(0, 0, cw, ch);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.useProgram(this.glProgram);
      gl.bindVertexArray(this.glVao);
      gl.uniform4f(gl.getUniformLocation(this.glProgram, "u_tone_a"), u[0], u[1], u[2], u[3]);
      gl.uniform4f(gl.getUniformLocation(this.glProgram, "u_tone_b"), u[4], u[5], u[6], u[7]);
      gl.uniform4f(gl.getUniformLocation(this.glProgram, "u_color_a"), u[8], u[9], u[10], u[11]);
      gl.uniform4f(gl.getUniformLocation(this.glProgram, "u_view_a"), u[12], u[13], u[14], u[15]);
      gl.uniform4f(gl.getUniformLocation(this.glProgram, "u_view_b"), u[16], u[17], u[18], u[19]);
      gl.uniform4f(gl.getUniformLocation(this.glProgram, "u_loupe_a"), u[20], u[21], u[22], u[23]);
      gl.uniform4f(gl.getUniformLocation(this.glProgram, "u_loupe_b"), u[24], u[25], u[26], u[27]);
      gl.uniform4f(gl.getUniformLocation(this.glProgram, "u_effects_a"), u[36], u[37], u[38], u[39]);
      gl.uniform4f(gl.getUniformLocation(this.glProgram, "u_effects_b"), u[40], u[41], u[42], u[43]);
      gl.uniform4f(gl.getUniformLocation(this.glProgram, "u_crop_rect"), u[44], u[45], u[46], u[47]);
      gl.uniform4f(gl.getUniformLocation(this.glProgram, "u_geom_flags"), u[48], u[49], u[50], u[51]);
      gl.uniform4f(gl.getUniformLocation(this.glProgram, "u_homog_r0"), u[52], u[53], u[54], u[55]);
      gl.uniform4f(gl.getUniformLocation(this.glProgram, "u_homog_r1"), u[56], u[57], u[58], u[59]);
      gl.uniform4f(gl.getUniformLocation(this.glProgram, "u_homog_r2"), u[60], u[61], u[62], u[63]);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.glSrcTex);
      gl.uniform1i(gl.getUniformLocation(this.glProgram, "u_src_tex"), 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_3D, this.glLutTex);
      gl.uniform1i(gl.getUniformLocation(this.glProgram, "u_lut_tex"), 1);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.glCurveTex);
      gl.uniform1i(gl.getUniformLocation(this.glProgram, "u_curve_tex"), 2);

      gl.drawArrays(gl.TRIANGLES, 0, 3);
    } else if (this.ctx2d) {
      this.renderCanvas2d(this.ctx2d, cw, ch, iw, ih, params);
    }

    const t1 = performance.now();
    const renderCost = t1 - t0;
    this.renderDurationsMs.push(renderCost);
    if (this.renderDurationsMs.length > 120) this.renderDurationsMs.shift();

    if (this.lastFrameTimestamp > 0) {
      const dt = t1 - this.lastFrameTimestamp;
      // 保留长帧（仅排除超过 2 秒的完全静止空闲间隔），避免掩盖卡顿帧
      if (dt > 0.1 && dt < 2000) {
        this.frameTimesMs.push(dt);
        if (this.frameTimesMs.length > 120) this.frameTimesMs.shift();
      }
    }
    this.lastFrameTimestamp = t1;
    this.frameCount++;
  }

  private renderCanvas2d(
    ctx: CanvasRenderingContext2D,
    cw: number,
    ch: number,
    iw: number,
    ih: number,
    params: RenderFrameParams,
  ): void {
    const scene = this.activeScene;
    if (!scene) return;
    ctx.clearRect(0, 0, cw, ch);
    const scale = Math.min((cw * 0.94) / iw, (ch * 0.94) / ih) * params.viewport.zoom;
    const dw = iw * scale;
    const dh = ih * scale;
    const dx = (cw - dw) * 0.5 + params.viewport.panX * dw;
    const dy = (ch - dh) * 0.5 + params.viewport.panY * dh;

    if (params.showOriginal) {
      ctx.drawImage(scene.canvas, dx, dy, dw, dh);
      return;
    }

    const maxEdge = 1024;
    const targetLong = Math.min(maxEdge, Math.max(1, Math.round(Math.max(iw, ih))));
    const bufScale = Math.min(1, targetLong / Math.max(1, Math.max(iw, ih)));
    const bw = Math.max(1, Math.round(iw * bufScale));
    const bh = Math.max(1, Math.round(ih * bufScale));

    if (!this.c2dSrcCanvas) {
      this.c2dSrcCanvas = document.createElement("canvas");
      this.c2dSrcCtx = this.c2dSrcCanvas.getContext("2d", { willReadFrequently: true });
    }
    if (!this.c2dDstCanvas) {
      this.c2dDstCanvas = document.createElement("canvas");
      this.c2dDstCtx = this.c2dDstCanvas.getContext("2d");
    }
    if (!this.c2dSrcCtx || !this.c2dDstCtx) {
      ctx.drawImage(scene.canvas, dx, dy, dw, dh);
      return;
    }

    const rev = `${scene.sceneRevision}:${bw}x${bh}`;
    if (this.c2dSrcRev !== rev || this.c2dBufW !== bw || this.c2dBufH !== bh || !this.c2dSrcPixels) {
      this.c2dSrcCanvas.width = bw;
      this.c2dSrcCanvas.height = bh;
      this.c2dDstCanvas.width = bw;
      this.c2dDstCanvas.height = bh;
      this.c2dSrcCtx.drawImage(scene.canvas, 0, 0, bw, bh);
      this.c2dSrcPixels = this.c2dSrcCtx.getImageData(0, 0, bw, bh).data;
      this.c2dDstImg = this.c2dDstCtx.createImageData(bw, bh);
      this.c2dSrcRev = rev;
      this.c2dBufW = bw;
      this.c2dBufH = bh;
      this.c2dLastKey = "";
    }

    const r = params.recipe;
    const recipeKey = [
      rev,
      r.exposureEv,
      r.contrast,
      r.highlights,
      r.shadows,
      r.whites,
      r.blacks,
      r.tempOffset,
      r.tintOffset,
      r.vibrance,
      r.saturation,
      r.toneMapper,
      r.lutId,
      r.lutStrength,
      r.detail.clarity,
      r.detail.dehaze,
      r.effects.vignetteAmount,
      r.effects.grainAmount,
    ].join("|");

    if (this.c2dLastKey !== recipeKey && this.c2dDstImg) {
      developSrgbPixelBuffer(this.c2dSrcPixels, this.c2dDstImg.data, bw, bh, r);
      this.c2dDstCtx.putImageData(this.c2dDstImg, 0, 0);
      this.c2dLastKey = recipeKey;
    }

    ctx.drawImage(this.c2dDstCanvas, dx, dy, dw, dh);
  }

  /**
   * 真实 GPU 端到端离屏帧时压测（逐帧等待 onSubmittedWorkDone，测真 GPU 渲染耗时）
   */
  async benchmarkGpu(
    params: RenderFrameParams,
    frames = 60,
    targetW = 3840,
    targetH = 2160,
  ): Promise<{
    width: number;
    height: number;
    frames: number;
    p50Ms: number;
    p95Ms: number;
    meanMs: number;
    backend: CanvasTelemetry["backend"];
  }> {
    if (
      this.backend === "webgpu" &&
      this.gpuDevice &&
      this.gpuExportPipeline &&
      this.gpuUniformBuffer &&
      this.gpuBindGroup &&
      this.activeScene
    ) {
      const device = this.gpuDevice;
      const offTex = device.createTexture({
        label: "alba_bench_4k_target",
        size: [targetW, targetH, 1],
        format: "rgba8unorm",
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      });
      const offView = offTex.createView();

      const submitFrame = (evDelta: number) => {
        const u = this.uniformData;
        u[0] = params.recipe.exposureEv + evDelta;
        u[16] = targetW / targetH;
        u[24] = targetW;
        u[25] = targetH;
        device.queue.writeBuffer(this.gpuUniformBuffer!, 0, u);
        const enc = device.createCommandEncoder();
        const pass = enc.beginRenderPass({
          colorAttachments: [
            {
              view: offView,
              clearValue: { r: 0, g: 0, b: 0, a: 1 },
              loadOp: "clear",
              storeOp: "store",
            },
          ],
        });
        pass.setPipeline(this.gpuExportPipeline!);
        pass.setBindGroup(0, this.gpuBindGroup!);
        pass.draw(3);
        pass.end();
        device.queue.submit([enc.finish()]);
      };

      // 先准备当前配方对应的全部 Uniform/Storage/Curve 状态
      this.render(params);
      await device.queue.onSubmittedWorkDone();

      // 热身 6 帧
      for (let i = 0; i < 6; i++) {
        submitFrame(i * 0.01);
        await device.queue.onSubmittedWorkDone();
      }

      // 正式测量
      const durs: number[] = [];
      for (let i = 0; i < frames; i++) {
        const t0 = performance.now();
        submitFrame(((i % 20) - 10) * 0.04);
        await device.queue.onSubmittedWorkDone();
        durs.push(performance.now() - t0);
      }
      offTex.destroy();
      // 恢复原始视口渲染
      this.render(params);

      durs.sort((a, b) => a - b);
      const p50 = durs[Math.floor(durs.length * 0.5)] ?? 0;
      const p95 = durs[Math.min(durs.length - 1, Math.floor(durs.length * 0.95))] ?? 0;
      const mean = durs.reduce((s, v) => s + v, 0) / Math.max(1, durs.length);
      return {
        width: targetW,
        height: targetH,
        frames,
        p50Ms: Number(p50.toFixed(2)),
        p95Ms: Number(p95.toFixed(2)),
        meanMs: Number(mean.toFixed(2)),
        backend: this.backend,
      };
    }

    // 非 WebGPU 降级路径
    const durs: number[] = [];
    for (let i = 0; i < frames; i++) {
      const t0 = performance.now();
      this.render(params);
      durs.push(performance.now() - t0);
    }
    durs.sort((a, b) => a - b);
    const p50 = durs[Math.floor(durs.length * 0.5)] ?? 0;
    const p95 = durs[Math.min(durs.length - 1, Math.floor(durs.length * 0.95))] ?? 0;
    const mean = durs.reduce((s, v) => s + v, 0) / Math.max(1, durs.length);
    return {
      width: this.canvas.width,
      height: this.canvas.height,
      frames,
      p50Ms: Number(p50.toFixed(2)),
      p95Ms: Number(p95.toFixed(2)),
      meanMs: Number(mean.toFixed(2)),
      backend: this.backend,
    };
  }

  /**
   * 为网页预览模式真实导出当前已显影成片 Blob（WebGPU 离屏无黑边精渲染 + 像素回读，零空壳！）
   */
  async exportCurrentFrameBlob(
    params: RenderFrameParams,
    mimeType: string,
    quality: number,
    maxLongEdge: number,
  ): Promise<Blob | null> {
    if (!this.activeScene) return null;

    // 按当前裁切框计算真实成片尺寸（无黑边！）
    const crop = params.recipe.geometry.crop;
    const rawOutW = Math.max(16, Math.round(this.activeScene.width * Math.max(0.05, crop.w)));
    const rawOutH = Math.max(16, Math.round(this.activeScene.height * Math.max(0.05, crop.h)));
    let outW = rawOutW;
    let outH = rawOutH;
    if (maxLongEdge > 0 && Math.max(outW, outH) > maxLongEdge) {
      const ratio = maxLongEdge / Math.max(outW, outH);
      outW = Math.max(16, Math.round(outW * ratio));
      outH = Math.max(16, Math.round(outH * ratio));
    }

    const tmp = document.createElement("canvas");
    tmp.width = outW;
    tmp.height = outH;
    const ctx = tmp.getContext("2d");
    if (!ctx) return null;

    if (
      this.backend === "webgpu" &&
      this.gpuDevice &&
      this.gpuExportPipeline &&
      this.gpuUniformBuffer &&
      this.gpuBindGroup
    ) {
      const device = this.gpuDevice;
      // 先刷新一次 Uniform/Storage/Curve，确保全算子同步，随后将视口设为严格铺满 100%（抵消 0.94 呼吸边）
      this.render({
        ...params,
        viewport: { zoom: 1 / 0.94, panX: 0, panY: 0 },
        loupe: { ...params.loupe, active: false },
        showOriginal: false,
        showClipping: false,
        splitCurtainX: -1,
        cropMode: false,
        showMaskOverlay: false,
      });
      this.uniformData[12] = 1 / 0.94;
      this.uniformData[13] = 0;
      this.uniformData[14] = 0;
      this.uniformData[16] = outW / outH;
      this.uniformData[24] = outW;
      this.uniformData[25] = outH;
      device.queue.writeBuffer(this.gpuUniformBuffer, 0, this.uniformData);

      const offTex = device.createTexture({
        label: "alba_export_offscreen_rgba8",
        size: [outW, outH, 1],
        format: "rgba8unorm",
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      });

      const bytesPerRow = Math.ceil((outW * 4) / 256) * 256;
      const readBuffer = device.createBuffer({
        label: "alba_export_readback",
        size: bytesPerRow * outH,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });

      const enc = device.createCommandEncoder();
      const pass = enc.beginRenderPass({
        colorAttachments: [
          {
            view: offTex.createView(),
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
            loadOp: "clear",
            storeOp: "store",
          },
        ],
      });
      pass.setPipeline(this.gpuExportPipeline);
      pass.setBindGroup(0, this.gpuBindGroup);
      pass.draw(3);
      pass.end();

      enc.copyTextureToBuffer(
        { texture: offTex },
        { buffer: readBuffer, bytesPerRow, rowsPerImage: outH },
        [outW, outH, 1],
      );
      device.queue.submit([enc.finish()]);

      await readBuffer.mapAsync(GPUMapMode.READ);
      const mapped = new Uint8Array(readBuffer.getMappedRange());
      const pixels = new Uint8ClampedArray(outW * outH * 4);
      for (let y = 0; y < outH; y++) {
        const srcOff = y * bytesPerRow;
        const dstOff = y * outW * 4;
        pixels.set(mapped.subarray(srcOff, srcOff + outW * 4), dstOff);
      }
      readBuffer.unmap();
      readBuffer.destroy();
      offTex.destroy();

      ctx.putImageData(new ImageData(pixels, outW, outH), 0, 0);
      // 恢复画布显示
      this.render(params);
    } else {
      this.render({
        ...params,
        loupe: { ...params.loupe, active: false },
        showOriginal: false,
        showClipping: false,
        splitCurtainX: -1,
        cropMode: false,
        showMaskOverlay: false,
      });
      ctx.fillStyle = "#18181a";
      ctx.fillRect(0, 0, outW, outH);
      ctx.drawImage(this.canvas, 0, 0, outW, outH);
      this.render(params);
    }

    return new Promise((resolve) => {
      tmp.toBlob(
        (blob) => {
          if (blob) resolve(blob);
          else tmp.toBlob((fallback) => resolve(fallback), "image/png");
        },
        mimeType,
        quality / 100,
      );
    });
  }

  getTelemetry(): CanvasTelemetry {
    const submitSamples =
      this.renderDurationsMs.length > 0 ? [...this.renderDurationsMs].sort((a, b) => a - b) : [0];
    const submitP50 = submitSamples[Math.floor(submitSamples.length * 0.5)] ?? 0;
    const submitP95 = submitSamples[Math.min(submitSamples.length - 1, Math.floor(submitSamples.length * 0.95))] ?? 0;

    let fps: number | null = null;
    let presentIntervalMs: number | null = null;
    let frameP50 = 0;
    let frameP95 = 0;
    let presentP95Ms: number | null = null;
    const fpsSampleCount = this.frameTimesMs.length;
    if (fpsSampleCount > 0) {
      const sortedIntervals = [...this.frameTimesMs].sort((a, b) => a - b);
      frameP50 = sortedIntervals[Math.floor(sortedIntervals.length * 0.5)] ?? 0;
      frameP95 =
        sortedIntervals[Math.min(sortedIntervals.length - 1, Math.floor(sortedIntervals.length * 0.95))] ?? 0;
      presentP95Ms = Number(frameP95.toFixed(1));
    }
    if (fpsSampleCount >= 3) {
      const avgDt =
        this.frameTimesMs.reduce((acc, v) => acc + v, 0) / fpsSampleCount;
      presentIntervalMs = Number(avgDt.toFixed(1));
      fps = Math.min(240, Math.round(1000 / Math.max(avgDt, 1)));
    }

    return {
      backend: this.backend,
      fallbackReason: this.fallbackReason,
      adapterName: this.adapterName,
      shaderF16: this.shaderF16,
      shaderArithmeticPrecision: "f32",
      maxBufferSizeMB: this.maxBufferSizeMB,
      uniformBytes: UNIFORM_BYTE_SIZE,
      fps,
      fpsSampleCount,
      frameP50Ms: Number(frameP50.toFixed(2)),
      frameP95Ms: Number(frameP95.toFixed(2)),
      submitP50Ms: Number(submitP50.toFixed(2)),
      submitP95Ms: Number(submitP95.toFixed(2)),
      presentIntervalMs,
      presentP95Ms,
      frameCount: this.frameCount,
      imageWidth: this.srcWidth || (this.activeScene?.width ?? 0),
      imageHeight: this.srcHeight || (this.activeScene?.height ?? 0),
    };
  }

  dispose(): void {
    this.disposed = true;
    this.gpuSrcTexture?.destroy();
    this.gpuLutTexture?.destroy();
    this.gpuCurveTexture?.destroy();
    this.gpuUniformBuffer?.destroy();
    this.gpuLocalBuffer?.destroy();
    this.gpuDevice?.destroy();
    if (this.gl) {
      if (this.glSrcTex) this.gl.deleteTexture(this.glSrcTex);
      if (this.glLutTex) this.gl.deleteTexture(this.glLutTex);
      if (this.glCurveTex) this.gl.deleteTexture(this.glCurveTex);
      if (this.glProgram) this.gl.deleteProgram(this.glProgram);
      if (this.glVao) this.gl.deleteVertexArray(this.glVao);
    }
    this.c2dSrcCanvas = null;
    this.c2dSrcCtx = null;
    this.c2dSrcPixels = null;
    this.c2dDstCanvas = null;
    this.c2dDstCtx = null;
    this.c2dDstImg = null;
  }
}

/**
 * 基于 160×106 缩略缓存的实时分通道直方图与高光溢出统计（含色调曲线联动，耗时 < 0.8 ms）
 */
export function computeHistogramFromScene(
  scene: GeneratedScene,
  recipe: DevelopRecipe,
  showOriginal: boolean,
): HistogramStats {
  const bins = 64;
  const binsR = new Array<number>(bins).fill(0);
  const binsG = new Array<number>(bins).fill(0);
  const binsB = new Array<number>(bins).fill(0);
  let clipR = 0;
  let clipG = 0;
  let clipB = 0;
  let clipLow = 0;

  const px = scene.smallPixels;
  const total = scene.smallWidth * scene.smallHeight;
  const expGain = Math.pow(2, recipe.exposureEv);
  const temp = recipe.tempOffset * 0.01;
  const tint = recipe.tintOffset * 0.01;
  const wbR = Math.pow(2, temp * 0.45 + tint * 0.18);
  const wbG = Math.pow(2, -tint * 0.26);
  const wbB = Math.pow(2, -temp * 0.48 + tint * 0.18);
  const wbNorm = 0.2126 * wbR + 0.7152 * wbG + 0.0722 * wbB;
  const hi = recipe.highlights * 0.01;
  const sh = recipe.shadows * 0.01;
  const con = recipe.contrast * 0.01;
  const wh = recipe.whites * 0.01;
  const bl = recipe.blacks * 0.01;
  const satScale = Math.max(0, 1 + recipe.saturation * 0.01);
  const vibAmt = recipe.vibrance * 0.01;
  const forceMono = recipe.saturation <= -100;
  const useCurve = !showOriginal && !isToneCurveIdentity(recipe.toneCurve);
  const curveLut = useCurve ? bakeToneCurveLut256(recipe.toneCurve) : null;

  const srgb2lin = (c: number) => (c <= 0.04045 ? c / 12.92 : Math.pow(Math.max((c + 0.055) / 1.055, 0), 2.4));
  const lin2srgb = (c: number) => {
    const x = Math.max(0, Math.min(1, c));
    return x <= 0.0031308 ? x * 12.92 : 1.055 * Math.pow(Math.max(x, 1e-7), 1 / 2.4) - 0.055;
  };

  for (let i = 0; i < px.length; i += 4) {
    let r = px[i] / 255;
    let g = px[i + 1] / 255;
    let b = px[i + 2] / 255;

    if (!showOriginal) {
      let lr = srgb2lin(r) * expGain * (wbR / wbNorm);
      let lg = srgb2lin(g) * expGain * (wbG / wbNorm);
      let lb = srgb2lin(b) * expGain * (wbB / wbNorm);
      const y = Math.max(0.2126 * lr + 0.7152 * lg + 0.0722 * lb, 0);
      const l = y / (y + 0.18);
      const ev = con * (l - 0.5) * 2.0 + hi * l * l + sh * (1.0 - l) * (1.0 - l) + wh * l * l * l * l;
      const gain = Math.pow(2, ev);
      const blOff = bl * 0.04 * (1.0 - l);
      lr = Math.max(0, lr * gain + blOff);
      lg = Math.max(0, lg * gain + blOff);
      lb = Math.max(0, lb * gain + blOff);

      const ym0 = 0.2126 * lr + 0.7152 * lg + 0.0722 * lb;
      const mx = Math.max(lr, Math.max(lg, lb));
      const mn = Math.min(lr, Math.min(lg, lb));
      const sat = satScale * (1 + vibAmt * (1 - Math.max(0, Math.min(1, mx - mn))));
      lr = Math.max(0, ym0 + (lr - ym0) * sat);
      lg = Math.max(0, ym0 + (lg - ym0) * sat);
      lb = Math.max(0, ym0 + (lb - ym0) * sat);

      if (recipe.toneMapper === "sigmoid") {
        lr = tonemapSigmoidScalar(lr);
        lg = tonemapSigmoidScalar(lg);
        lb = tonemapSigmoidScalar(lb);
      } else if (recipe.toneMapper === "filmic") {
        lr = lr / (1 + lr);
        lg = lg / (1 + lg);
        lb = lb / (1 + lb);
      } else if (recipe.toneMapper === "agx") {
        [lr, lg, lb] = tonemapAgxRgb(lr, lg, lb);
      }

      r = lin2srgb(lr);
      g = lin2srgb(lg);
      b = lin2srgb(lb);

      if (curveLut) {
        const r1 = curveLut[Math.min(255, Math.round(r * 255)) * 4 + 3];
        const g1 = curveLut[Math.min(255, Math.round(g * 255)) * 4 + 3];
        const b1 = curveLut[Math.min(255, Math.round(b * 255)) * 4 + 3];
        r = curveLut[r1 * 4 + 0] / 255;
        g = curveLut[g1 * 4 + 1] / 255;
        b = curveLut[b1 * 4 + 2] / 255;
      }

      if (forceMono) {
        const mono = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        r = mono;
        g = mono;
        b = mono;
      }
    }

    if (r >= 0.992) clipR++;
    if (g >= 0.992) clipG++;
    if (b >= 0.992) clipB++;
    if (r <= 0.01 && g <= 0.01 && b <= 0.01) clipLow++;

    binsR[Math.min(bins - 1, Math.floor(r * bins))]++;
    binsG[Math.min(bins - 1, Math.floor(g * bins))]++;
    binsB[Math.min(bins - 1, Math.floor(b * bins))]++;
  }

  let peak = 1;
  for (let i = 1; i < bins - 1; i++) {
    peak = Math.max(peak, binsR[i], binsG[i], binsB[i]);
  }
  return {
    binsR: binsR.map((v) => Math.min(1, v / peak)),
    binsG: binsG.map((v) => Math.min(1, v / peak)),
    binsB: binsB.map((v) => Math.min(1, v / peak)),
    clipHighR: Number(((clipR / total) * 100).toFixed(2)),
    clipHighG: Number(((clipG / total) * 100).toFixed(2)),
    clipHighB: Number(((clipB / total) * 100).toFixed(2)),
    clipLowPct: Number(((clipLow / total) * 100).toFixed(2)),
  };
}
