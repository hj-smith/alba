import developWgsl from "../../shaders/alba_develop.wgsl?raw";
import type {
  CanvasTelemetry,
  DevelopRecipe,
  HistogramStats,
  LoupeState,
  LutPresetId,
  ToneMapperMode,
  ViewportTransform,
} from "../types/alba";
import { buildProceduralLut3D, type GeneratedScene } from "./syntheticAssets";

export const UNIFORM_BYTE_SIZE = 112; // 7 × vec4<f32>

const TONE_MAPPER_INDEX: Record<ToneMapperMode, number> = {
  agx: 0,
  sigmoid: 1,
  filmic: 2,
  neutral: 3,
};

export interface RenderFrameParams {
  recipe: DevelopRecipe;
  viewport: ViewportTransform;
  loupe: LoupeState;
  showOriginal: boolean;
  showClipping: boolean;
  splitCurtainX: number; // <0 关闭，0..1 开启
}

// ── WebGL2 透明降级着色器（保持相同 112 字节语义、AgX、OkLCh 与 Z 键放大镜） ──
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
uniform sampler2D u_src_tex;
uniform highp sampler3D u_lut_tex;

float srgb_to_lin_c(float c) { return c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4); }
vec3 srgb_to_lin(vec3 c) { return vec3(srgb_to_lin_c(c.r), srgb_to_lin_c(c.g), srgb_to_lin_c(c.b)); }
float lin_to_srgb_c(float c) {
  float x = clamp(c, 0.0, 1.0);
  return x <= 0.0031308 ? x * 12.92 : 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}
vec3 lin_to_srgb(vec3 c) { return vec3(lin_to_srgb_c(c.r), lin_to_srgb_c(c.g), lin_to_srgb_c(c.b)); }
float scbrt(float x) { return sign(x) * pow(abs(x), 1.0 / 3.0); }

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
  return pow(v, vec3(2.2));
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

vec2 map_uv(vec2 uv) {
  float zoom = max(u_view_a.x, 0.05);
  vec2 pan = u_view_a.yz;
  float ia = max(u_view_a.w, 0.01);
  float ca = max(u_view_b.x, 0.01);
  vec2 p = uv - vec2(0.5);
  if (ca > ia) p.x *= ca / ia; else p.y *= ia / ca;
  p /= (zoom * 0.94);
  return p + vec2(0.5) - pan;
}

void main() {
  vec2 csize = max(u_loupe_b.xy, vec2(1.0));
  vec2 isize = max(u_loupe_b.zw, vec2(1.0));
  vec2 frag_px = v_uv * csize;
  vec2 lcenter = u_loupe_a.yz * csize;
  float lrad = max(u_loupe_a.w, 40.0);
  float d = length(frag_px - lcenter);
  vec2 suv = map_uv(v_uv);
  bool in_loupe = false;
  if (u_loupe_a.x > 0.5 && d <= lrad + 2.0) {
    if (d > lrad - 1.5) { outColor = vec4(0.886, 0.706, 0.471, 0.96); return; }
    suv = map_uv(u_loupe_a.yz) + (frag_px - lcenter) / isize;
    in_loupe = true;
  }
  if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) {
    outColor = in_loupe ? vec4(0.094, 0.094, 0.102, 1.0) : vec4(0.0);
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
    rgb *= (0.18 * pow(yn / 0.18, exp2(con * 0.65))) / yn;
  }
  rgb = max(rgb, vec3(0.0));
  int tm = int(floor(u_color_a.w + 0.5));
  if (tm == 0) rgb = tonemap_agx(rgb);
  else if (tm == 1) { vec3 p = pow(rgb, vec3(1.6)); rgb = p / (p + vec3(0.24)); }
  else if (tm == 2) rgb = clamp((rgb * (2.51 * rgb + 0.03)) / (rgb * (2.43 * rgb + 0.59) + 0.14), 0.0, 1.0);
  else rgb = clamp(rgb, 0.0, 1.0);

  float vib = u_color_a.x * 0.01;
  float sat = u_color_a.y * 0.01;
  if (abs(vib) > 1e-4 || abs(sat) > 1e-4) {
    vec3 lab = lin_to_oklab(rgb);
    float ch = length(lab.yz);
    float scale = max(0.0, (1.0 + sat * 0.85) * (1.0 + vib * 0.72 * (1.0 - smoothstep(0.04, 0.28, ch))));
    rgb = clamp(oklab_to_lin(vec3(lab.x, lab.yz * scale)), 0.0, 1.0);
  }
  vec3 srgb = lin_to_srgb(rgb);
  float ls = clamp(u_color_a.z, 0.0, 1.0);
  if (ls > 1e-4) {
    vec3 lcoord = srgb * (16.0 / 17.0) + vec3(0.5 / 17.0);
    srgb = mix(srgb, texture(u_lut_tex, lcoord).rgb, ls);
  }
  if (u_view_b.z > 0.5) {
    float mx = max(srgb.r, max(srgb.g, srgb.b));
    float mn = min(srgb.r, min(srgb.g, srgb.b));
    if (mx >= 0.996) srgb = mix(srgb, vec3(0.878, 0.353, 0.310), 0.75);
    else if (mn <= 0.004) srgb = mix(srgb, vec3(0.290, 0.561, 0.906), 0.75);
  }
  outColor = vec4(clamp(srgb, 0.0, 1.0), 1.0);
}`;

/**
 * 零拷贝 GPU 显影画布引擎（首选 WebGPU 共享 WGSL，无 WebGPU 时透明降级至 WebGL2 / Canvas2D）。
 * 每次滑块拖动仅更新 112 字节 Uniform 缓冲，像素常驻 VRAM。
 */
export class WebGpuCanvasEngine {
  private canvas: HTMLCanvasElement;
  private uniformData = new Float32Array(28); // 28 * 4 = 112 bytes
  private backend: CanvasTelemetry["backend"] = "initializing";
  private fallbackReason: string | null = null;
  private adapterName = "探测中…";
  private shaderF16 = false;
  private maxBufferSizeMB = 0;

  // WebGPU 资源
  private gpuDevice: GPUDevice | null = null;
  private gpuContext: GPUCanvasContext | null = null;
  private gpuFormat: GPUTextureFormat = "bgra8unorm";
  private gpuPipeline: GPURenderPipeline | null = null;
  private gpuUniformBuffer: GPUBuffer | null = null;
  private gpuSampler: GPUSampler | null = null;
  private gpuSrcTexture: GPUTexture | null = null;
  private gpuLutTexture: GPUTexture | null = null;
  private gpuBindGroup: GPUBindGroup | null = null;

  // WebGL2 降级资源
  private gl: WebGL2RenderingContext | null = null;
  private glProgram: WebGLProgram | null = null;
  private glSrcTex: WebGLTexture | null = null;
  private glLutTex: WebGLTexture | null = null;
  private glVao: WebGLVertexArrayObject | null = null;

  // Canvas2D 最终兜底
  private ctx2d: CanvasRenderingContext2D | null = null;

  private activeScene: GeneratedScene | null = null;
  private activeLutId: LutPresetId = "none";

  // 帧时间遥测（滚动 120 帧窗口，计算真实 p50 / p95 / FPS）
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
      this.fallbackReason ?? "当前环境不支持 WebGPU 与 WebGL2，已降级至 Canvas2D";
    return this.getTelemetry();
  }

  private async tryInitWebGpu(): Promise<boolean> {
    if (typeof navigator === "undefined" || !("gpu" in navigator) || !navigator.gpu) {
      this.fallbackReason = "navigator.gpu 不可用（WebGPU 未启用或上下文非安全源）";
      return false;
    }
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (this.disposed) return false;
      if (!adapter) {
        this.fallbackReason = "navigator.gpu.requestAdapter() 返回 null（无可用 GPU 适配器）";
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

      const context = this.canvas.getContext("webgpu");
      if (!context) {
        this.fallbackReason = "canvas.getContext('webgpu') 返回 null";
        device.destroy();
        return false;
      }

      const format = navigator.gpu.getPreferredCanvasFormat();
      context.configure({
        device,
        format,
        alphaMode: "premultiplied",
      });

      const shaderModule = device.createShaderModule({
        label: "alba_develop_shared_wgsl",
        code: developWgsl,
      });

      const pipeline = device.createRenderPipeline({
        label: "alba_develop_pipeline",
        layout: "auto",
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

      const uniformBuffer = device.createBuffer({
        label: "alba_develop_uniforms_112b",
        size: UNIFORM_BYTE_SIZE,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });

      const sampler = device.createSampler({
        magFilter: "linear",
        minFilter: "linear",
        addressModeU: "clamp-to-edge",
        addressModeV: "clamp-to-edge",
        addressModeW: "clamp-to-edge",
      });

      this.gpuDevice = device;
      this.gpuContext = context;
      this.gpuFormat = format;
      this.gpuPipeline = pipeline;
      this.gpuUniformBuffer = uniformBuffer;
      this.gpuSampler = sampler;
      this.uploadLut("none");
      return true;
    } catch (err) {
      this.fallbackReason = `WebGPU 初始化异常: ${err instanceof Error ? err.message : String(err)}`;
      return false;
    }
  }

  private tryInitWebGl2(): boolean {
    const gl = this.canvas.getContext("webgl2", {
      alpha: true,
      antialias: false,
      premultipliedAlpha: true,
      preserveDrawingBuffer: false,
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
    this.uploadLut("none");
    return true;
  }

  uploadScene(scene: GeneratedScene): void {
    this.activeScene = scene;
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

  private rebuildWebGpuBindGroup(): void {
    if (
      !this.gpuDevice ||
      !this.gpuPipeline ||
      !this.gpuUniformBuffer ||
      !this.gpuSampler ||
      !this.gpuSrcTexture ||
      !this.gpuLutTexture
    ) {
      return;
    }
    this.gpuBindGroup = this.gpuDevice.createBindGroup({
      label: "alba_develop_bind_group",
      layout: this.gpuPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.gpuUniformBuffer } },
        { binding: 1, resource: this.gpuSrcTexture.createView() },
        { binding: 2, resource: this.gpuSampler },
        { binding: 3, resource: this.gpuLutTexture.createView({ dimension: "3d" }) },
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

    if (params.recipe.lutId !== this.activeLutId) {
      this.uploadLut(params.recipe.lutId);
    }

    const cw = Math.max(1, this.canvas.width);
    const ch = Math.max(1, this.canvas.height);
    const iw = this.activeScene.width;
    const ih = this.activeScene.height;
    const dpr = window.devicePixelRatio || 1;

    // 填充 112 字节 Uniform（绝不传像素！）
    const u = this.uniformData;
    // tone_a
    u[0] = params.recipe.exposureEv;
    u[1] = params.recipe.contrast;
    u[2] = params.recipe.highlights;
    u[3] = params.recipe.shadows;
    // tone_b
    u[4] = params.recipe.whites;
    u[5] = params.recipe.blacks;
    u[6] = params.recipe.tempOffset * 0.01;
    u[7] = params.recipe.tintOffset * 0.01;
    // color_a
    u[8] = params.recipe.vibrance;
    u[9] = params.recipe.saturation;
    u[10] = params.recipe.lutId === "none" ? 0 : params.recipe.lutStrength * 0.01;
    u[11] = TONE_MAPPER_INDEX[params.recipe.toneMapper];
    // view_a
    u[12] = params.viewport.zoom;
    u[13] = params.viewport.panX;
    u[14] = params.viewport.panY;
    u[15] = iw / ih;
    // view_b
    u[16] = cw / ch;
    u[17] = params.showOriginal ? 1 : 0;
    u[18] = params.showClipping ? 1 : 0;
    u[19] = params.splitCurtainX;
    // loupe_a
    u[20] = params.loupe.active ? 1 : 0;
    u[21] = params.loupe.uvX;
    u[22] = params.loupe.uvY;
    u[23] = params.loupe.radiusPx * dpr;
    // loupe_b
    u[24] = cw;
    u[25] = ch;
    u[26] = iw;
    u[27] = ih;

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
      this.glLutTex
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

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.glSrcTex);
      gl.uniform1i(gl.getUniformLocation(this.glProgram, "u_src_tex"), 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_3D, this.glLutTex);
      gl.uniform1i(gl.getUniformLocation(this.glProgram, "u_lut_tex"), 1);

      gl.drawArrays(gl.TRIANGLES, 0, 3);
    } else if (this.ctx2d) {
      const ctx = this.ctx2d;
      ctx.clearRect(0, 0, cw, ch);
      const scale = Math.min((cw * 0.94) / iw, (ch * 0.94) / ih) * params.viewport.zoom;
      const dw = iw * scale;
      const dh = ih * scale;
      const dx = (cw - dw) * 0.5 + params.viewport.panX * dw;
      const dy = (ch - dh) * 0.5 + params.viewport.panY * dh;
      ctx.drawImage(this.activeScene.canvas, dx, dy, dw, dh);
    }

    const t1 = performance.now();
    const renderCost = t1 - t0;
    this.renderDurationsMs.push(renderCost);
    if (this.renderDurationsMs.length > 120) this.renderDurationsMs.shift();

    if (this.lastFrameTimestamp > 0) {
      const dt = t1 - this.lastFrameTimestamp;
      if (dt > 0.1 && dt < 250) {
        this.frameTimesMs.push(dt);
        if (this.frameTimesMs.length > 120) this.frameTimesMs.shift();
      }
    }
    this.lastFrameTimestamp = t1;
    this.frameCount++;
  }

  getTelemetry(): CanvasTelemetry {
    const samples =
      this.renderDurationsMs.length > 0 ? [...this.renderDurationsMs].sort((a, b) => a - b) : [0];
    const p50 = samples[Math.floor(samples.length * 0.5)] ?? 0;
    const p95 = samples[Math.min(samples.length - 1, Math.floor(samples.length * 0.95))] ?? 0;

    let fps = 60;
    if (this.frameTimesMs.length >= 3) {
      const avgDt =
        this.frameTimesMs.reduce((acc, v) => acc + v, 0) / this.frameTimesMs.length;
      fps = Math.min(240, Math.round(1000 / Math.max(avgDt, 1)));
    }

    return {
      backend: this.backend,
      fallbackReason: this.fallbackReason,
      adapterName: this.adapterName,
      shaderF16: this.shaderF16,
      maxBufferSizeMB: this.maxBufferSizeMB,
      uniformBytes: UNIFORM_BYTE_SIZE,
      fps,
      frameP50Ms: Number(p50.toFixed(2)),
      frameP95Ms: Number(p95.toFixed(2)),
      frameCount: this.frameCount,
      imageWidth: this.activeScene?.width ?? 0,
      imageHeight: this.activeScene?.height ?? 0,
    };
  }

  dispose(): void {
    this.disposed = true;
    this.gpuSrcTexture?.destroy();
    this.gpuLutTexture?.destroy();
    this.gpuUniformBuffer?.destroy();
    this.gpuDevice?.destroy();
    if (this.gl) {
      if (this.glSrcTex) this.gl.deleteTexture(this.glSrcTex);
      if (this.glLutTex) this.gl.deleteTexture(this.glLutTex);
      if (this.glProgram) this.gl.deleteProgram(this.glProgram);
      if (this.glVao) this.gl.deleteVertexArray(this.glVao);
    }
  }
}

/**
 * 基于 160×106 缩略缓存的实时分通道直方图与高光溢出统计（零 GPU 回读，耗时 < 0.8 ms）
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
  const conPow = Math.pow(2, recipe.contrast * 0.0065);
  const satScale = Math.max(0, 1 + recipe.saturation * 0.0085 + recipe.vibrance * 0.0045);

  for (let i = 0; i < px.length; i += 4) {
    let r = px[i] / 255;
    let g = px[i + 1] / 255;
    let b = px[i + 2] / 255;

    if (!showOriginal) {
      // 快速线性近似（与 GPU 视觉趋势一致）
      let lr = r * r * expGain * (wbR / wbNorm);
      let lg = g * g * expGain * (wbG / wbNorm);
      let lb = b * b * expGain * (wbB / wbNorm);
      const y = Math.max(0.2126 * lr + 0.7152 * lg + 0.0722 * lb, 1e-4);
      const hiW = Math.max(0, Math.min(1, (y - 0.28) / 1.1));
      const shW = 1 - Math.max(0, Math.min(1, (y - 0.02) / 0.3));
      const gain = Math.pow(2, hi * 1.1 * hiW + sh * 1.3 * shW);
      lr *= gain;
      lg *= gain;
      lb *= gain;
      if (Math.abs(recipe.contrast) > 0.5) {
        const y2 = Math.max(0.2126 * lr + 0.7152 * lg + 0.0722 * lb, 1e-4);
        const cg = (0.18 * Math.pow(y2 / 0.18, conPow)) / y2;
        lr *= cg;
        lg *= cg;
        lb *= cg;
      }
      // 柔和压缩
      if (recipe.toneMapper !== "neutral") {
        lr = lr / (lr + 0.32) * 1.24;
        lg = lg / (lg + 0.32) * 1.24;
        lb = lb / (lb + 0.32) * 1.24;
      }
      const ym = 0.2126 * lr + 0.7152 * lg + 0.0722 * lb;
      r = Math.sqrt(Math.max(0, Math.min(1, ym + (lr - ym) * satScale)));
      g = Math.sqrt(Math.max(0, Math.min(1, ym + (lg - ym) * satScale)));
      b = Math.sqrt(Math.max(0, Math.min(1, ym + (lb - ym) * satScale)));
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
