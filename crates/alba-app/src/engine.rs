//! Alba 统一无头引擎：打通 RAW 解码 → DCP 色彩配置 → GPU/CPU 显影 → 标定 → 选片 → Match Look → 导出。

use std::collections::HashMap;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Instant, UNIX_EPOCH};

use alba_ai_ops::{AiProgram, apply_ai_program};
use alba_color::{
    geometry::{self, Opcode},
    icc,
    lut::Cube,
    matrix,
};
use alba_cull::{CullBatchResult, CullPipelineConfig, cull_raw_batch};
use alba_export::{
    BuiltinEncoder, Collision, Encoding, ExportFormat, ExportOptions, RgbInput, Samples, export,
};
use alba_hostshare::{HostShareConfig, evaluate_budget};
use alba_model::{
    AlbaEditRecipe, AlbaError, AssetId, ColorDomain, GlobalWhiteboxParams, ImageF32, RawDecoder,
    RawInfo, RecipeId, Result, SensorFrame,
};
use alba_pipeline::{finish::Finish, gpu_exec::Gpu, raw_gpu::RawGpu};
use alba_postproc::apply_postproc;
use alba_raw::FlashRawDecoder;
use alba_taste::match_look::{MatchLookResult, solve_match_look};
use glam::{Vec3, vec3};
use image::{
    RgbImage,
    codecs::{jpeg::JpegEncoder, webp::WebPEncoder},
};
use lru::LruCache;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::calibrate::{ImageOklabSummary, SliderCalibrationTable};
use crate::dcp::discover_dcp_for_camera;
use crate::postproc_bridge::recipe_to_postproc;

/// 进程级常驻 DX12/Vulkan GPU 与 10 条预编译 WGSL 管线（避免每张照片重复编译耗费 2~4 秒）。
static SHARED_GPU: OnceLock<std::result::Result<Gpu, String>> = OnceLock::new();
static SHARED_RAW_GPU: OnceLock<std::result::Result<RawGpu<'static>, String>> = OnceLock::new();

fn shared_gpu() -> Result<(&'static Gpu, &'static RawGpu<'static>)> {
    let gpu = SHARED_GPU
        .get_or_init(|| Gpu::new().map_err(|e| e.to_string()))
        .as_ref()
        .map_err(|e| AlbaError::Render(e.clone()))?;
    let raw_gpu = SHARED_RAW_GPU
        .get_or_init(|| RawGpu::new(gpu).map_err(|e| e.to_string()))
        .as_ref()
        .map_err(|e| AlbaError::Render(e.clone()))?;
    Ok((gpu, raw_gpu))
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct SensorCacheKey {
    path: PathBuf,
    file_len: u64,
    mtime_ns: u128,
    sample: blake3::Hash,
    enable_local_dcp: bool,
    extra_dcp_dirs: Vec<PathBuf>,
}

struct CachedSensor {
    frame: SensorFrame,
    ops: Vec<Opcode>,
    dcp_profile_name: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct LinearBaseKey {
    path: PathBuf,
    file_len: u64,
    mtime_ns: u128,
    sample: blake3::Hash,
    enable_local_dcp: bool,
    extra_dcp_dirs: Vec<PathBuf>,
    capture: bool,
    temp_k_bits: Option<u32>,
    tint_bits: Option<u32>,
    highlight_reconstruction: bool,
    lens_correction: bool,
    max_long_edge: Option<u32>,
    allow_gpu: bool,
}

struct CachedLinearBase {
    image: Arc<ImageF32>,
    raw_info: RawInfo,
    dcp_profile_name: Option<String>,
    used_gpu: bool,
    gpu_fallback_reason: Option<String>,
}

struct ByteCache<K: std::hash::Hash + Eq, V> {
    entries: LruCache<K, (Arc<V>, usize)>,
    used: usize,
    budget: usize,
}
impl<K: std::hash::Hash + Eq, V> ByteCache<K, V> {
    fn new(budget: usize) -> Self {
        Self {
            entries: LruCache::unbounded(),
            used: 0,
            budget,
        }
    }
    fn get(&mut self, k: &K) -> Option<&Arc<V>> {
        self.entries.get(k).map(|(v, _)| v)
    }
    fn put(&mut self, k: K, v: Arc<V>, bytes: usize) {
        if bytes > self.budget {
            return;
        }
        if let Some((_, old)) = self.entries.put(k, (v, bytes)) {
            self.used -= old;
        }
        self.used += bytes;
        while self.used > self.budget {
            self.used -= self.entries.pop_lru().unwrap().1.1;
        }
    }
    fn clear(&mut self) {
        self.entries.clear();
        self.used = 0;
    }
}
fn sensor_cache() -> &'static Mutex<ByteCache<SensorCacheKey, CachedSensor>> {
    static CACHE: OnceLock<Mutex<ByteCache<SensorCacheKey, CachedSensor>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(ByteCache::new(384 << 20)))
}
fn linear_base_cache() -> &'static Mutex<ByteCache<LinearBaseKey, CachedLinearBase>> {
    static CACHE: OnceLock<Mutex<ByteCache<LinearBaseKey, CachedLinearBase>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(ByteCache::new(320 << 20)))
}

/// 清空进程内 RAW 传感器与场景线性工作底图 LRU 缓存（供内存释放或基准冷测使用）。
pub fn clear_engine_caches() {
    if let Ok(mut c) = sensor_cache().lock() {
        c.clear();
    }
    if let Ok(mut c) = linear_base_cache().lock() {
        c.clear();
    }
}

fn file_stamp(path: &Path) -> (u64, u128) {
    match std::fs::metadata(path) {
        Ok(m) => {
            let len = m.len();
            let ns = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            (len, ns)
        }
        Err(_) => (0, 0),
    }
}

fn load_cached_sensor(
    path: &Path,
    enable_local_dcp: bool,
    extra_dcp_dirs: &[PathBuf],
) -> Result<(Arc<CachedSensor>, f64)> {
    let (file_len, mtime_ns) = file_stamp(path);
    let key = SensorCacheKey {
        path: path.to_path_buf(),
        file_len,
        mtime_ns,
        sample: sample_raw(path, file_len)?,
        enable_local_dcp,
        extra_dcp_dirs: extra_dcp_dirs.to_vec(),
    };
    if let Ok(mut guard) = sensor_cache().lock()
        && let Some(hit) = guard.get(&key)
    {
        return Ok((Arc::clone(hit), 0.0));
    }

    let decoder = FlashRawDecoder;
    let t_dec = Instant::now();
    let mut frame: SensorFrame = decoder.decode(path)?;
    let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let dcp_profile_name =
        ensure_camera_matrices(&mut frame.info, enable_local_dcp, extra_dcp_dirs);
    let mut ops = load_opcodes(&decoder, path)?;
    if ops.is_empty()
        && let Some(warp) = alba_pipeline::nikon_zoom_warp(&frame.info)
    {
        ops.push(warp);
    }
    let cached = Arc::new(CachedSensor {
        frame,
        ops,
        dcp_profile_name,
    });
    if let Ok(mut guard) = sensor_cache().lock() {
        guard.put(
            key,
            Arc::clone(&cached),
            cached.frame.data.capacity() * size_of::<u16>()
                + cached.ops.capacity() * size_of::<Opcode>()
                + cached
                    .ops
                    .iter()
                    .map(|op| match op {
                        Opcode::Gain(map) => map.gains.capacity() * size_of::<f32>(),
                        Opcode::Warp(warp) => warp.coefficients.capacity() * size_of::<[f32; 6]>(),
                    })
                    .sum::<usize>(),
        );
    }
    Ok((cached, decode_ms))
}

const RAW_EXTENSIONS: &[&str] = &[
    "nef", "dng", "arw", "cr2", "cr3", "raf", "orf", "rw2", "pef", "srw", "iiq", "3fr",
];

/// 判断路径是否是支持的 RAW 扩展名。
pub fn is_raw_file(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| {
            let lower = ext.to_ascii_lowercase();
            RAW_EXTENSIONS.contains(&lower.as_str())
        })
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum TaskClass {
    #[default]
    Interactive,
    Background,
}
/// 显影执行选项。
#[derive(Debug, Clone)]
pub struct DevelopOptions {
    pub task_class: TaskClass,
    /// 目标最大长边（`None` = 全分辨率；`Some(2048)` 自动启用高速半尺寸/缩放代理）。
    pub max_long_edge: Option<u32>,
    /// 优先使用 DX12/Vulkan GPU 管线（遇到主机礼让窗口或设备受限时自动回退 CPU 等价管线）。
    pub prefer_gpu: bool,
    /// 允许自动查找本机安装的通用 `.dcp` 相机配置。
    pub enable_local_dcp: bool,
    pub extra_dcp_dirs: Vec<PathBuf>,
    /// 可选显式 `.cube` 外观 3D LUT 路径与强度（0…1）。
    pub look_cube_path: Option<PathBuf>,
    pub look_strength: f32,
    /// 目标输出色彩域（默认 sRGB）。
    pub output_domain: ColorDomain,
    /// 可选主机算力礼让配置（自动发现本机状态目录）。
    pub host_share: HostShareConfig,
}

/// 可通过 ALBA_HOST_SHARE_DIR 指向本机资源管家的状态目录。
fn local_host_share() -> HostShareConfig {
    let root = std::env::var_os("ALBA_HOST_SHARE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../团队/资源调度")
        });
    let state = |name| {
        let path = root.join(name);
        path.is_file().then_some(path)
    };
    HostShareConfig {
        quota_path: state("份额.json"),
        gpu_lease_path: state("GPU租约状态.json"),
        gpu_queue_path: state("GPU队列状态.json"),
        ..Default::default()
    }
}

impl Default for DevelopOptions {
    fn default() -> Self {
        Self {
            task_class: TaskClass::Interactive,
            max_long_edge: None,
            prefer_gpu: true,
            enable_local_dcp: true,
            extra_dcp_dirs: Vec::new(),
            look_cube_path: None,
            look_strength: 1.0,
            output_domain: ColorDomain::Srgb,
            host_share: local_host_share(),
        }
    }
}

/// 显影完成后的完整结果（显示域 RGB f32 + 元数据 + 精准溢出/OkLab 诊断）。
#[derive(Debug, Clone)]
pub struct DevelopedPhoto {
    pub image: ImageF32,
    pub raw_info: RawInfo,
    pub dcp_profile_name: Option<String>,
    pub used_gpu: bool,
    pub gpu_fallback_reason: Option<String>,
    pub decode_ms: f64,
    pub develop_ms: f64,
    pub total_ms: f64,
    /// 输出域分通道高光溢出占比（%）：R/G/B >= 0.996
    pub clip_high_pct: [f32; 3],
    /// 输出域分通道暗部死黑占比（%）：R/G/B <= 0.004
    pub clip_low_pct: [f32; 3],
    pub oklab: ImageOklabSummary,
}

impl DevelopedPhoto {
    /// 转为 8 位 sRGB 字节缓冲（预览与编码用）。
    pub fn to_rgb8(&self) -> Vec<u8> {
        self.image
            .data
            .par_iter()
            .map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect()
    }

    /// 转为 16 位 RGB 字节缓冲（高质量导出用）。
    pub fn to_rgb16(&self) -> Vec<u16> {
        self.image
            .data
            .par_iter()
            .map(|&v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16)
            .collect()
    }
}

/// 补齐相机矩阵：优先本机已安装 `.dcp` → 文件自带 → 标准 sRGB 线性保底矩阵。
fn ensure_camera_matrices(
    info: &mut RawInfo,
    enable_local_dcp: bool,
    extra_dcp_dirs: &[PathBuf],
) -> Option<String> {
    let embedded = info.forward_matrix_1.is_some() || info.color_matrix_1.is_some();
    if enable_local_dcp && let Some(dcp) = discover_dcp_for_camera(&info.model, extra_dcp_dirs) {
        let name = if dcp.profile_name.is_empty() {
            dcp.unique_camera_model.clone()
        } else {
            dcp.profile_name.clone()
        };
        dcp.apply_to_raw_info(info);
        return Some(name);
    }
    if embedded {
        return None;
    }
    // 兜底：XYZ D65 → 线性 sRGB 矩阵，保证无矩阵冷门机身也绝不崩溃。
    info.color_matrix_1 = Some([
        3.2406, -1.5372, -0.4986, -0.9689, 1.8758, 0.0415, 0.0557, -0.2040, 1.0570,
    ]);
    info.calibration_illuminant_1 = Some(21);
    Some("Alba Fallback Matrix".into())
}

fn load_look_cube(recipe: &AlbaEditRecipe, opts: &DevelopOptions) -> Result<(Option<Cube>, f32)> {
    if let Some(path) = &opts.look_cube_path {
        let text = std::fs::read_to_string(path).map_err(|e| AlbaError::io(path, e))?;
        return Ok((
            Some(Cube::parse(&text)?),
            opts.look_strength.clamp(0.0, 1.0),
        ));
    }
    let mut layers = Vec::new();
    for layer in &recipe.luts {
        if !layer.enabled
            || layer.strength <= 0.0
            || layer.source.is_empty()
            || layer.source == "none"
        {
            continue;
        }
        let path = Path::new(&layer.source);
        let cube = if let Some(c) = alba_color::lut::builtin_lut(&layer.source) {
            c
        } else {
            let text = std::fs::read_to_string(path)
                .map_err(|_| AlbaError::NotFound(format!("找不到 LUT 资源：{}", layer.source)))?;
            Cube::parse(&text)?
        };
        layers.push((cube, layer.strength.clamp(0., 1.)));
    }
    match layers.len() {
        0 => Ok((None, 0.)),
        1 => {
            let (cube, strength) = layers.pop().unwrap();
            Ok((Some(cube), strength))
        }
        _ => {
            // Finish 只有一个 LUT 槽，按配方次序将各层残差烘焙为一张表。
            let mut cube = Cube::identity(33);
            let m = matrix::srgb();
            let inv = m.inverse();
            cube.values.par_iter_mut().for_each(|v| {
                let input = inv * v.map(alba_color::lut::decode_srgb);
                let result = layers
                    .iter()
                    .fold(input, |p, (c, strength)| c.apply(p, *strength));
                *v = (m * result).map(alba_color::lut::encode_srgb);
            });
            Ok((Some(cube), 1.))
        }
    }
}

fn load_opcodes(decoder: &FlashRawDecoder, path: &Path) -> Result<Vec<Opcode>> {
    if let Some(raw_bytes) = decoder.opcode_list3_bytes(path)? {
        return geometry::parse(&raw_bytes);
    }
    Ok(Vec::new())
}

fn shot_neutral(info: &RawInfo) -> Vec3 {
    info.as_shot_neutral
        .map(Vec3::from_array)
        .filter(|v| v.x > 0.0 && v.y > 0.0 && v.z > 0.0 && v.is_finite())
        .unwrap_or(Vec3::ONE)
}

/// 完整显影单张真实 RAW（支持 Nikon Z7 II NEF、DJI 100 MP DNG 等）。
///
/// 采用进程级常驻 DX12 GPU 单例 + 传感器/场景线性底图 LRU 缓存 + 场景线性专业后期算子：
/// - 冷启首张 45 MP NEF 2048px 代理约 120~200 ms；
/// - 滑块/曲线/HSL/LUT/AI 多步重算命中线性底图缓存仅约 8~25 ms；
/// - 默认无后期算子的全分辨率导出走零中间拷贝 GPU-to-GPU 管线。
pub fn develop_raw_to_photo(
    path: &Path,
    recipe: &AlbaEditRecipe,
    opts: &DevelopOptions,
) -> Result<DevelopedPhoto> {
    let t_total = Instant::now();
    let (look_cube, look_strength) = load_look_cube(recipe, opts)?;

    let budget = evaluate_budget(&opts.host_share);
    let allow_gpu = opts.prefer_gpu
        && if opts.task_class == TaskClass::Interactive {
            budget.allow_gpu_interactive
        } else {
            budget.allow_gpu_batch
        };
    let display_lut = if opts.output_domain != ColorDomain::Srgb {
        let profile = icc::profile(opts.output_domain.clone())?;
        let icc_bytes = profile
            .encode()
            .map_err(|e| AlbaError::Render(e.to_string()))?;
        Some(icc::display_lut(&icc_bytes)?)
    } else {
        None
    };

    if !is_raw_file(path) {
        let (base, _) =
            crate::hypercompose_ops::load_photo_linear_with_exif(path, opts.max_long_edge)?;
        let image = finish_from_linear_base(
            Arc::new(base),
            recipe,
            opts,
            allow_gpu,
            look_cube.as_ref(),
            look_strength,
            display_lut.as_ref(),
        )?;
        let (clip_high_pct, clip_low_pct, oklab) = compute_image_diagnostics(&image);
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.;
        return Ok(DevelopedPhoto {
            image,
            raw_info: RawInfo::default(),
            dcp_profile_name: None,
            used_gpu: false,
            gpu_fallback_reason: None,
            decode_ms: 0.,
            develop_ms: total_ms,
            total_ms,
            clip_high_pct,
            clip_low_pct,
            oklab,
        });
    }
    let (file_len, mtime_ns) = file_stamp(path);
    let capture = use_capture(recipe, opts);
    let base_key = LinearBaseKey {
        capture,
        path: path.to_path_buf(),
        file_len,
        mtime_ns,
        sample: sample_raw(path, file_len)?,
        enable_local_dcp: opts.enable_local_dcp,
        extra_dcp_dirs: opts.extra_dcp_dirs.clone(),
        temp_k_bits: recipe.global.temperature_k.map(f32::to_bits),
        tint_bits: recipe.global.tint.map(f32::to_bits),
        highlight_reconstruction: recipe.global.highlight_reconstruction,
        lens_correction: recipe.global.lens_correction,
        max_long_edge: opts.max_long_edge,
        allow_gpu,
    };

    // 热路径 1：直接命中已裁切/旋转/缩放的场景线性 Rec.2020 底图（滑块微调 / AI 多轮迭代零重解码）
    let cached_hit = linear_base_cache()
        .lock()
        .ok()
        .and_then(|mut c| c.get(&base_key).cloned());
    if let Some(base) = cached_hit {
        let t_dev = Instant::now();
        let img = finish_from_linear_base(
            Arc::clone(&base.image),
            recipe,
            opts,
            allow_gpu,
            look_cube.as_ref(),
            look_strength,
            display_lut.as_ref(),
        )?;
        let develop_ms = t_dev.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        let (clip_high_pct, clip_low_pct, oklab) = compute_image_diagnostics(&img);
        return Ok(DevelopedPhoto {
            image: img,
            raw_info: base.raw_info.clone(),
            dcp_profile_name: base.dcp_profile_name.clone(),
            used_gpu: base.used_gpu,
            gpu_fallback_reason: base.gpu_fallback_reason.clone(),
            decode_ms: 0.0,
            develop_ms,
            total_ms,
            clip_high_pct,
            clip_low_pct,
            oklab,
        });
    }

    // 加载或命中解码后的传感器帧
    let (sensor, decode_ms) =
        load_cached_sensor(path, opts.enable_local_dcp, &opts.extra_dcp_dirs)?;
    let frame = &sensor.frame;
    let ops = &sensor.ops;
    let dcp_profile_name = sensor.dcp_profile_name.clone();

    let t_dev = Instant::now();
    let use_half = opts
        .max_long_edge
        .is_some_and(|edge| edge <= frame.info.width.max(frame.info.height) / 2);
    let base_w = if use_half {
        frame.info.width / 2
    } else {
        frame.info.width
    };
    let base_h = if use_half {
        frame.info.height / 2
    } else {
        frame.info.height
    };
    let neutral = shot_neutral(&frame.info);

    // 预检后期算子、超人类 AI 程序与光学实验室是否恒等（用于决定全分辨率导出能否走纯 GPU-to-GPU 零中间拷贝快道）
    let probe_pp = recipe_to_postproc(recipe, base_w, base_h);
    let has_ai_program = extract_ai_program(recipe)?.is_some();
    let has_optical_lab = extract_optical_lab(recipe)?.is_some();
    if opts.max_long_edge.is_none()
        && probe_pp.is_identity()
        && !has_ai_program
        && !has_optical_lab
        && allow_gpu
    {
        match try_develop_gpu_direct(
            frame,
            &recipe.global,
            5500.0,
            neutral,
            ops,
            false,
            capture,
            look_cube.as_ref(),
            look_strength,
            display_lut.as_ref(),
        ) {
            Ok(rgba_out) => {
                let mut img =
                    rgba4_to_image_f32(&rgba_out, base_w, base_h, opts.output_domain.clone());
                drop(rgba_out);
                img = apply_default_crop_and_orientation(img, &frame.info, false);
                let develop_ms = t_dev.elapsed().as_secs_f64() * 1000.0;
                let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
                let (clip_high_pct, clip_low_pct, oklab) = compute_image_diagnostics(&img);
                return Ok(DevelopedPhoto {
                    image: img,
                    raw_info: frame.info.clone(),
                    dcp_profile_name,
                    used_gpu: true,
                    gpu_fallback_reason: None,
                    decode_ms,
                    develop_ms,
                    total_ms,
                    clip_high_pct,
                    clip_low_pct,
                    oklab,
                });
            }
            Err(_) => {
                // 回落下方统一线性底图 + CPU/GPU 显影路径
            }
        }
    }

    // 统一计算场景线性 Rec.2020 底图（优先复用常驻 DX12 RawGpu，失败自动回退 CPU）
    let mut used_gpu = false;
    let mut gpu_fallback_reason = if !allow_gpu && opts.prefer_gpu {
        Some(budget.reason)
    } else {
        None
    };

    let linear_img = if allow_gpu {
        match compute_linear_gpu(
            frame,
            &recipe.global,
            5500.0,
            neutral,
            ops,
            use_half,
            capture,
        ) {
            Ok(rgba) => {
                used_gpu = true;
                rgba4_to_image_f32(&rgba, base_w, base_h, ColorDomain::LinearRec2020)
            }
            Err(err) => {
                gpu_fallback_reason = Some(err.to_string());
                compute_linear_cpu(
                    frame,
                    &recipe.global,
                    5500.0,
                    neutral,
                    ops,
                    use_half,
                    capture,
                )?
            }
        }
    } else {
        compute_linear_cpu(
            frame,
            &recipe.global,
            5500.0,
            neutral,
            ops,
            use_half,
            capture,
        )?
    };

    let mut base_img = apply_default_crop_and_orientation(linear_img, &frame.info, use_half);
    if let Some(max_edge) = opts.max_long_edge {
        base_img = resize_image_f32_if_needed(base_img, max_edge);
    }

    let base_img = Arc::new(base_img);
    {
        let entry = Arc::new(CachedLinearBase {
            image: Arc::clone(&base_img),
            raw_info: frame.info.clone(),
            dcp_profile_name: dcp_profile_name.clone(),
            used_gpu,
            gpu_fallback_reason: gpu_fallback_reason.clone(),
        });
        if let Ok(mut guard) = linear_base_cache().lock() {
            guard.put(base_key, entry, base_img.data.capacity() * size_of::<f32>());
        }
    }

    let img = finish_from_linear_base(
        base_img,
        recipe,
        opts,
        allow_gpu,
        look_cube.as_ref(),
        look_strength,
        display_lut.as_ref(),
    )?;

    let develop_ms = t_dev.elapsed().as_secs_f64() * 1000.0;
    let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
    let (clip_high_pct, clip_low_pct, oklab) = compute_image_diagnostics(&img);

    Ok(DevelopedPhoto {
        image: img,
        raw_info: frame.info.clone(),
        dcp_profile_name,
        used_gpu,
        gpu_fallback_reason,
        decode_ms,
        develop_ms,
        total_ms,
        clip_high_pct,
        clip_low_pct,
        oklab,
    })
}

fn recipe_layer<T: serde::de::DeserializeOwned>(
    recipe: &AlbaEditRecipe,
    key: &str,
) -> Result<Option<T>> {
    recipe
        .extra
        .get(key)
        .filter(|v| !v.is_null())
        .map(|v| {
            serde_json::from_value(v.clone())
                .map_err(|e| AlbaError::Decode(format!("配方字段 {key} 无效：{e}")))
        })
        .transpose()
}

fn extract_ai_program(recipe: &AlbaEditRecipe) -> Result<Option<AiProgram>> {
    Ok(recipe_layer::<AiProgram>(recipe, "ai_program")?.filter(|p| !p.is_empty()))
}

fn extract_optical_lab(recipe: &AlbaEditRecipe) -> Result<Option<crate::OpticalLabConfig>> {
    Ok(recipe_layer::<crate::OpticalLabConfig>(recipe, "optical_lab")?.filter(|p| !p.is_empty()))
}

/// 打样前应用与成片相同的 Finish，用单位显示 LUT 保留 Rec.2020 原色。
pub(crate) fn proof_input(
    path: &Path,
    recipe: &AlbaEditRecipe,
    opts: &DevelopOptions,
) -> Result<ImageF32> {
    let base = develop_raw_to_linear(path, recipe, opts)?;
    let (look, strength) = load_look_cube(recipe, opts)?;
    let mut img = finish_from_linear_base(
        Arc::new(base),
        recipe,
        opts,
        false,
        look.as_ref(),
        strength,
        Some(&Cube::identity(2)),
    )?;
    img.data
        .par_iter_mut()
        .for_each(|c| *c = alba_color::lut::decode_srgb(*c));
    img.domain = ColorDomain::LinearRec2020;
    Ok(img)
}

/// 在场景线性 Rec.2020 底图上依次执行专业后期算子、超人类 AI 程序化算子、光学胶片实验室与末段 Finish 色调映射/显示编码。
fn finish_from_linear_base(
    linear_base: Arc<ImageF32>,
    recipe: &AlbaEditRecipe,
    opts: &DevelopOptions,
    allow_gpu: bool,
    look_cube: Option<&Cube>,
    look_strength: f32,
    display_lut: Option<&Cube>,
) -> Result<ImageF32> {
    let linear_ref = edit_linear(linear_base, recipe)?;
    let finish = Finish {
        global: &recipe.global,
        balance: Vec3::ONE,
        look: look_cube,
        strength: look_strength,
        display: display_lut,
    };

    let (width, height) = (linear_ref.width, linear_ref.height);
    if allow_gpu
        && u64::from(width) * u64::from(height) >= 8_000_000
        && let Ok((gpu, _)) = shared_gpu()
        && let Ok(mut stage) = gpu.cache(&image_f32_to_rgba4(&linear_ref), look_cube, display_lut)
        && stage
            .dispatch(&recipe.global, Vec3::ONE, look_strength)
            .is_ok()
        && let Ok(pixels) = stage.read()
    {
        return Ok(rgba4_to_image_f32(
            &pixels,
            width,
            height,
            opts.output_domain.clone(),
        ));
    }
    // CPU 分块转换，避免同时保留两张全分辨率 RGBA 缓冲。
    let mut data = Arc::unwrap_or_clone(linear_ref).data;
    data.par_chunks_mut(3 * 131072).for_each(|tile| {
        let rgba: Vec<_> = tile
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| [p[0], p[1], p[2], 1.])
            .collect();
        for (dst, pixel) in tile
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(finish.cpu(&rgba))
        {
            dst.copy_from_slice(&pixel[..3]);
        }
    });
    Ok(ImageF32 {
        width,
        height,
        domain: opts.output_domain.clone(),
        data,
    })
}

fn edit_linear(base: Arc<ImageF32>, recipe: &AlbaEditRecipe) -> Result<Arc<ImageF32>> {
    let pp = recipe_to_postproc(recipe, base.width, base.height);
    let program = extract_ai_program(recipe)?;
    let optical = extract_optical_lab(recipe)?;
    if pp.is_identity() && program.is_none() && optical.is_none() {
        return Ok(base);
    }
    let mut image = Arc::unwrap_or_clone(base);
    if !pp.is_identity() {
        image = apply_postproc(image, &pp);
    }
    if let Some(program) = program {
        image = apply_ai_program(image, &program)?;
    }
    if let Some(cfg) = optical {
        image = crate::apply_optical_lab_linear(&image, &cfg)?;
    }
    Ok(Arc::new(image))
}

/// 导出用的场景线性图，曝光只应用一次，保留几何、局部、AI 和光学调整。
pub fn develop_raw_to_edited_linear(
    path: &Path,
    recipe: &AlbaEditRecipe,
    opts: &DevelopOptions,
) -> Result<ImageF32> {
    let base = develop_raw_to_linear(path, recipe, opts)?;
    let mut image = Arc::unwrap_or_clone(edit_linear(Arc::new(base), recipe)?);
    let (look, strength) = load_look_cube(recipe, opts)?;
    let mut finish = Finish::new(&recipe.global);
    finish.look = look.as_ref();
    finish.strength = strength;
    finish.apply_creative_grade_linear(&mut image.data);
    Ok(image)
}

#[derive(Debug, Clone)]
pub struct LinearProxyF16 {
    pub width: u32,
    pub height: u32,
    pub rgba16f_le: Vec<u8>,
    pub dcp_profile_name: Option<String>,
    pub elapsed_ms: f64,
}
pub fn develop_raw_to_linear_proxy_f16(path: &Path, max_long_edge: u32) -> Result<LinearProxyF16> {
    let start = Instant::now();
    if max_long_edge == 0 {
        return Err(AlbaError::Unsupported("长边必须大于零".into()));
    }
    let opts = DevelopOptions {
        max_long_edge: Some(max_long_edge),
        ..Default::default()
    };
    let image = develop_raw_to_linear(path, &AlbaEditRecipe::default(), &opts)?;
    let dcp_profile_name = if is_raw_file(path) {
        load_cached_sensor(path, true, &[])?
            .0
            .dcp_profile_name
            .clone()
    } else {
        None
    };
    let rgba16f_le = alba_pro_export::exr_export::rgba16f_le(&image);
    Ok(LinearProxyF16 {
        width: image.width,
        height: image.height,
        rgba16f_le,
        dcp_profile_name,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.,
    })
}

/// 相机底片（线性 Rec.2020，保留高光与负噪点），不叠加手动曝光、局部处理或 Finish。
pub fn develop_raw_to_linear(
    path: &Path,
    recipe: &AlbaEditRecipe,
    opts: &DevelopOptions,
) -> Result<ImageF32> {
    if !is_raw_file(path) {
        let (image, _) =
            crate::hypercompose_ops::load_photo_linear_with_exif(path, opts.max_long_edge)?;
        return Ok(image);
    }
    let (sensor, _) = load_cached_sensor(path, opts.enable_local_dcp, &opts.extra_dcp_dirs)?;
    let frame = &sensor.frame;
    let ops = &sensor.ops;
    let use_half = opts
        .max_long_edge
        .is_some_and(|edge| edge <= frame.info.width.max(frame.info.height) / 2);
    let base_w = if use_half {
        frame.info.width / 2
    } else {
        frame.info.width
    };
    let base_h = if use_half {
        frame.info.height / 2
    } else {
        frame.info.height
    };
    let neutral = shot_neutral(&frame.info);

    let budget = evaluate_budget(&opts.host_share);
    let allow_gpu = opts.prefer_gpu
        && if opts.task_class == TaskClass::Interactive {
            budget.allow_gpu_interactive
        } else {
            budget.allow_gpu_batch
        };
    let capture = use_capture(recipe, opts);
    let mut img = if allow_gpu {
        match compute_linear_gpu(
            frame,
            &recipe.global,
            5500.0,
            neutral,
            ops,
            use_half,
            capture,
        ) {
            Ok(rgba) => rgba4_to_image_f32(&rgba, base_w, base_h, ColorDomain::LinearRec2020),
            Err(_) => compute_linear_cpu(
                frame,
                &recipe.global,
                5500.0,
                neutral,
                ops,
                use_half,
                capture,
            )?,
        }
    } else {
        compute_linear_cpu(
            frame,
            &recipe.global,
            5500.0,
            neutral,
            ops,
            use_half,
            capture,
        )?
    };

    img = apply_default_crop_and_orientation(img, &frame.info, use_half);
    if let Some(max_edge) = opts.max_long_edge {
        img = resize_image_f32_if_needed(img, max_edge);
    }
    Ok(img)
}

fn use_capture(recipe: &AlbaEditRecipe, opts: &DevelopOptions) -> bool {
    recipe.detail.sharpen_amount == 0. && opts.max_long_edge.is_none_or(|n| n >= 512)
}
#[allow(clippy::too_many_arguments)]
fn try_develop_gpu_direct(
    frame: &SensorFrame,
    global: &GlobalWhiteboxParams,
    default_temp_k: f32,
    shot_neutral: Vec3,
    ops: &[Opcode],
    half: bool,
    capture: bool,
    look: Option<&Cube>,
    strength: f32,
    display: Option<&Cube>,
) -> Result<Vec<[f32; 4]>> {
    let (gpu, raw_gpu) = shared_gpu()?;
    let working = raw_gpu.develop_with_capture(
        frame,
        global,
        default_temp_k,
        shot_neutral,
        ops,
        half,
        capture,
    )?;
    let mut stage = gpu.cache_buffer(&working, look, display)?;
    stage.dispatch(global, Vec3::ONE, strength)?;
    stage.read()
}

fn compute_linear_gpu(
    frame: &SensorFrame,
    global: &GlobalWhiteboxParams,
    default_temp_k: f32,
    shot_neutral: Vec3,
    ops: &[Opcode],
    half: bool,
    capture: bool,
) -> Result<Vec<[f32; 4]>> {
    let (gpu, raw_gpu) = shared_gpu()?;
    let working = raw_gpu.develop_with_capture(
        frame,
        global,
        default_temp_k,
        shot_neutral,
        ops,
        half,
        capture,
    )?;
    gpu.read_buffer(&working)
}

fn compute_linear_cpu(
    frame: &SensorFrame,
    global: &GlobalWhiteboxParams,
    default_temp_k: f32,
    neutral: Vec3,
    ops: &[Opcode],
    half: bool,
    capture: bool,
) -> Result<ImageF32> {
    let linear_rgb = alba_pipeline::develop_with_capture(
        frame,
        global,
        default_temp_k,
        neutral,
        ops,
        half,
        capture,
    )?;
    let w = if half {
        frame.info.width / 2
    } else {
        frame.info.width
    };
    let h = if half {
        frame.info.height / 2
    } else {
        frame.info.height
    };
    let mut data = vec![0.0_f32; linear_rgb.len() * 3];
    data.par_chunks_exact_mut(3)
        .zip(linear_rgb.par_iter())
        .for_each(|(dst, px)| {
            dst[0] = px.x;
            dst[1] = px.y;
            dst[2] = px.z;
        });
    Ok(ImageF32 {
        width: w,
        height: h,
        domain: ColorDomain::LinearRec2020,
        data,
    })
}

fn rgba4_to_image_f32(rgba: &[[f32; 4]], width: u32, height: u32, domain: ColorDomain) -> ImageF32 {
    let mut data = vec![0.0_f32; rgba.len() * 3];
    data.par_chunks_exact_mut(3)
        .zip(rgba.par_iter())
        .for_each(|(dst, px)| {
            dst[0] = px[0];
            dst[1] = px[1];
            dst[2] = px[2];
        });
    ImageF32 {
        width,
        height,
        domain,
        data,
    }
}

fn image_f32_to_rgba4(img: &ImageF32) -> Vec<[f32; 4]> {
    img.data
        .par_chunks_exact(3)
        .map(|px| [px[0], px[1], px[2], 1.0])
        .collect()
}

fn apply_default_crop_and_orientation(mut img: ImageF32, info: &RawInfo, half: bool) -> ImageF32 {
    let div = if half { 2 } else { 1 };
    if let Some(arr) = info
        .extra
        .get("default_crop_xywh")
        .and_then(|v| v.as_array())
        && arr.len() == 4
    {
        let cx = (arr[0].as_u64().unwrap_or(0) as u32) / div;
        let cy = (arr[1].as_u64().unwrap_or(0) as u32) / div;
        let cw = (arr[2].as_u64().unwrap_or(0) as u32) / div;
        let ch = (arr[3].as_u64().unwrap_or(0) as u32) / div;
        if cw > 0
            && ch > 0
            && cx + cw <= img.width
            && cy + ch <= img.height
            && (cx > 0 || cy > 0 || cw < img.width || ch < img.height)
        {
            let row = cw as usize * 3;
            for y in 0..ch as usize {
                let start = ((y + cy as usize) * img.width as usize + cx as usize) * 3;
                img.data.copy_within(start..start + row, y * row);
            }
            img.data.truncate(row * ch as usize);
            img.width = cw;
            img.height = ch;
        }
    }

    match info.orientation {
        3 => rotate_180(img),
        6 => rotate_90_cw(img),
        8 => rotate_270_cw(img),
        _ => img,
    }
}

fn rotate_180(img: ImageF32) -> ImageF32 {
    let w = img.width as usize;
    let h = img.height as usize;
    let src = &img.data;
    let mut out = vec![0.0_f32; src.len()];
    out.par_chunks_exact_mut(w * 3)
        .enumerate()
        .for_each(|(ny, row)| {
            let sy = h - 1 - ny;
            for x in 0..w {
                let s = (sy * w + (w - 1 - x)) * 3;
                let d = x * 3;
                row[d..d + 3].copy_from_slice(&src[s..s + 3]);
            }
        });
    ImageF32 {
        width: img.width,
        height: img.height,
        domain: img.domain,
        data: out,
    }
}

fn rotate_90_cw(img: ImageF32) -> ImageF32 {
    let w = img.width as usize;
    let h = img.height as usize;
    let src = &img.data;
    let mut out = vec![0.0_f32; src.len()];
    out.par_chunks_exact_mut(h * 3)
        .enumerate()
        .for_each(|(ny, row)| {
            let sx = ny;
            for nx in 0..h {
                let sy = h - 1 - nx;
                let s = (sy * w + sx) * 3;
                let d = nx * 3;
                row[d..d + 3].copy_from_slice(&src[s..s + 3]);
            }
        });
    ImageF32 {
        width: img.height,
        height: img.width,
        domain: img.domain,
        data: out,
    }
}

fn rotate_270_cw(img: ImageF32) -> ImageF32 {
    let w = img.width as usize;
    let h = img.height as usize;
    let src = &img.data;
    let mut out = vec![0.0_f32; src.len()];
    out.par_chunks_exact_mut(h * 3)
        .enumerate()
        .for_each(|(ny, row)| {
            let sx = w - 1 - ny;
            for nx in 0..h {
                let sy = nx;
                let s = (sy * w + sx) * 3;
                let d = nx * 3;
                row[d..d + 3].copy_from_slice(&src[s..s + 3]);
            }
        });
    ImageF32 {
        width: img.height,
        height: img.width,
        domain: img.domain,
        data: out,
    }
}

fn resize_image_f32_if_needed(img: ImageF32, max_long_edge: u32) -> ImageF32 {
    let long = img.width.max(img.height);
    if max_long_edge == 0 || long <= max_long_edge {
        return img;
    }
    let scale = f64::from(max_long_edge) / f64::from(long);
    let nw = ((f64::from(img.width) * scale).round() as u32).max(1);
    let nh = ((f64::from(img.height) * scale).round() as u32).max(1);
    let mut data = vec![0.0_f32; nw as usize * nh as usize * 3];
    let sw = img.width as usize;
    let sh = img.height as usize;
    let dw = nw as usize;
    let dh = nh as usize;
    // 在整数公共网格上求交，最后才归一化。非整数倍率也覆盖全部源像素。
    let spans = |src: usize, dst: usize| {
        (0..dst)
            .map(|i| {
                let start = i * src;
                let end = start + src;
                (start / dst..end.div_ceil(dst))
                    .map(|j| {
                        let overlap = end.min((j + 1) * dst) - start.max(j * dst);
                        (j, overlap as f32 / src as f32)
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    let xs = spans(sw, dw);
    let ys = spans(sh, dh);
    data.par_chunks_mut(dw * 3)
        .zip(ys)
        .for_each(|(row, lines)| {
            for (out, columns) in row.as_chunks_mut::<3>().0.iter_mut().zip(&xs) {
                let mut sum = Vec3::ZERO;
                for &(y, wy) in &lines {
                    for &(x, wx) in columns {
                        sum += Vec3::from_slice(&img.data[(y * sw + x) * 3..]) * (wx * wy);
                    }
                }
                out.copy_from_slice(&sum.to_array());
            }
        });
    ImageF32 {
        width: nw,
        height: nh,
        domain: img.domain,
        data,
    }
}

fn srgb_to_linear(v: f32) -> f32 {
    let x = v.clamp(0.0, 1.0);
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

/// 统计输出域分通道高光溢出 / 暗部死黑与 OkLab 摘要（步进采样，单帧 < 2 ms）。
pub fn compute_image_diagnostics(img: &ImageF32) -> ([f32; 3], [f32; 3], ImageOklabSummary) {
    let total_px = (img.width as usize).saturating_mul(img.height as usize);
    if total_px == 0 {
        return ([0.0; 3], [0.0; 3], ImageOklabSummary::default());
    }
    let step = (total_px / 65_536).max(1);
    let mut sampled = 0usize;
    let mut hi = [0usize; 3];
    let mut lo = [0usize; 3];
    let mut ls = Vec::with_capacity((total_px / step).min(70_000));
    let mut sum_l = 0.0_f64;
    let mut sum_a = 0.0_f64;
    let mut sum_b = 0.0_f64;
    let mut sum_c = 0.0_f64;
    let mut any_hi = 0usize;
    let mut all_lo = 0usize;

    let srgb_to_xyz = matrix::xyz() * matrix::srgb().inverse();
    for idx in (0..total_px).step_by(step) {
        let base = idx * 3;
        let r = img.data[base];
        let g = img.data[base + 1];
        let b = img.data[base + 2];
        if r >= 0.996 {
            hi[0] += 1;
        }
        if g >= 0.996 {
            hi[1] += 1;
        }
        if b >= 0.996 {
            hi[2] += 1;
        }
        if r >= 0.996 && g >= 0.996 && b >= 0.996 {
            any_hi += 1;
        }
        if r <= 0.004 {
            lo[0] += 1;
        }
        if g <= 0.004 {
            lo[1] += 1;
        }
        if b <= 0.004 {
            lo[2] += 1;
        }
        if r <= 0.004 && g <= 0.004 && b <= 0.004 {
            all_lo += 1;
        }

        let lin = vec3(srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b));
        let lab = matrix::xyz_to_lab(srgb_to_xyz * lin);
        ls.push(lab.x);
        sum_l += f64::from(lab.x);
        sum_a += f64::from(lab.y);
        sum_b += f64::from(lab.z);
        sum_c += f64::from(lab.y.hypot(lab.z));
        sampled += 1;
    }

    ls.sort_by(f32::total_cmp);
    let q = |pct: f32| -> f32 {
        let i = ((ls.len() - 1) as f32 * pct).round() as usize;
        ls[i]
    };
    let n = sampled as f32;
    let clip_high_pct = hi.map(|c| c as f32 * 100.0 / n);
    let clip_low_pct = lo.map(|c| c as f32 * 100.0 / n);
    let oklab = ImageOklabSummary {
        l_mean: (sum_l / f64::from(n)) as f32,
        l_p10: q(0.10),
        l_p90: q(0.90),
        chroma_mean: (sum_c / f64::from(n)) as f32,
        a_mean: (sum_a / f64::from(n)) as f32,
        b_mean: (sum_b / f64::from(n)) as f32,
        highlight_clip_pct: any_hi as f32 * 100.0 / n,
        shadow_clip_pct: all_lo as f32 * 100.0 / n,
    };
    (clip_high_pct, clip_low_pct, oklab)
}

/// 针对一张真实 RAW 现场采样 MonetGPT 滑块物理效果标定表（复用传感器缓存，耗时通常 < 100 ms）。
pub fn calibrate_raw_sliders(
    path: &Path,
    base_recipe: &AlbaEditRecipe,
    opts: &DevelopOptions,
) -> Result<SliderCalibrationTable> {
    let (sensor, _) = load_cached_sensor(path, opts.enable_local_dcp, &opts.extra_dcp_dirs)?;
    let frame = &sensor.frame;
    let ops = &sensor.ops;
    let neutral = shot_neutral(&frame.info);
    let linear = alba_pipeline::develop(frame, &base_recipe.global, 5500.0, neutral, ops, true)?;
    let w = frame.info.width / 2;
    let h = frame.info.height / 2;

    // 下采样到 ~256px 线性样本做极速滑块微扰探测
    let step = ((w.max(h) / 256).max(1)) as usize;
    let sw = (w as usize).div_ceil(step);
    let sh = (h as usize).div_ceil(step);
    let mut sample_rgba = Vec::with_capacity(sw * sh);
    for y in (0..h as usize).step_by(step) {
        for x in (0..w as usize).step_by(step) {
            let v = linear[y * w as usize + x];
            sample_rgba.push([v.x, v.y, v.z, 1.0]);
        }
    }

    let eval_summary = |g: &GlobalWhiteboxParams| -> ImageOklabSummary {
        let out = Finish::new(g).cpu(&sample_rgba);
        let img = rgba4_to_image_f32(&out, sw as u32, sh as u32, ColorDomain::Srgb);
        compute_image_diagnostics(&img).2
    };

    let baseline = eval_summary(&base_recipe.global);
    let mut table = SliderCalibrationTable {
        camera_model: frame.info.model.clone(),
        tone_mapper: serde_json::to_string(&base_recipe.global.tone_mapper)
            .unwrap_or_else(|_| "agx".into())
            .trim_matches('"')
            .to_owned(),
        samples: Vec::new(),
    };

    type ProbeFn = Box<dyn Fn(&mut GlobalWhiteboxParams)>;
    let probes: Vec<(&str, f32, &str, ProbeFn)> = vec![
        (
            "exposure_ev",
            -1.0,
            "EV",
            Box::new(|g| g.exposure_ev -= 1.0),
        ),
        ("exposure_ev", 0.5, "EV", Box::new(|g| g.exposure_ev += 0.5)),
        ("exposure_ev", 1.0, "EV", Box::new(|g| g.exposure_ev += 1.0)),
        ("contrast", -40.0, "", Box::new(|g| g.contrast -= 40.0)),
        ("contrast", 40.0, "", Box::new(|g| g.contrast += 40.0)),
        ("highlights", -60.0, "", Box::new(|g| g.highlights -= 60.0)),
        ("highlights", 60.0, "", Box::new(|g| g.highlights += 60.0)),
        ("shadows", -50.0, "", Box::new(|g| g.shadows -= 50.0)),
        ("shadows", 50.0, "", Box::new(|g| g.shadows += 50.0)),
        ("whites", -40.0, "", Box::new(|g| g.whites -= 40.0)),
        ("whites", 40.0, "", Box::new(|g| g.whites += 40.0)),
        ("blacks", -30.0, "", Box::new(|g| g.blacks -= 30.0)),
        ("blacks", 30.0, "", Box::new(|g| g.blacks += 30.0)),
        ("vibrance", 35.0, "", Box::new(|g| g.vibrance += 35.0)),
        ("saturation", 35.0, "", Box::new(|g| g.saturation += 35.0)),
    ];

    for (name, val, unit, mutate) in probes {
        let mut g = base_recipe.global.clone();
        mutate(&mut g);
        let probed = eval_summary(&g);
        table.record_probe(name, val, unit, &baseline, &probed);
    }

    Ok(table)
}

/// 将显影结果编码为轻量化 JPEG 预览字节（零多余克隆 + Rayon 并行，用于云端大模型看图与桌面端预览）。
pub fn encode_jpeg_preview(photo: &DevelopedPhoto, max_edge: u32, quality: u8) -> Result<Vec<u8>> {
    let resized_owned;
    let src = if max_edge > 0 && photo.image.width.max(photo.image.height) > max_edge {
        resized_owned = resize_image_f32_if_needed(photo.image.clone(), max_edge);
        &resized_owned
    } else {
        &photo.image
    };
    let rgb8: Vec<u8> = src
        .data
        .par_iter()
        .map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect();
    let mut buf = Vec::new();
    let mut enc = JpegEncoder::new_with_quality(&mut buf, quality.clamp(30, 98));
    enc.encode(&rgb8, src.width, src.height, image::ExtendedColorType::Rgb8)
        .map_err(|e| AlbaError::Render(format!("JPEG 预览编码失败：{e}")))?;
    Ok(buf)
}

/// 从显影全分辨率图像按相对坐标 `(nx, ny)`（0…1）切出 `crop_px × crop_px` 无损 WebP 原生 100% 裁片。
pub fn encode_crop_lossless_webp(
    photo: &DevelopedPhoto,
    nx: f32,
    ny: f32,
    crop_px: u32,
) -> Result<(Vec<u8>, [u32; 4])> {
    let w = photo.image.width;
    let h = photo.image.height;
    let size = crop_px.clamp(64, 512).min(w).min(h);
    let cx = (nx.clamp(0.0, 1.0) * w as f32).round() as u32;
    let cy = (ny.clamp(0.0, 1.0) * h as f32).round() as u32;
    let x0 = cx.saturating_sub(size / 2).min(w.saturating_sub(size));
    let y0 = cy.saturating_sub(size / 2).min(h.saturating_sub(size));

    let mut rgb8 = Vec::with_capacity(size as usize * size as usize * 3);
    for y in y0..y0 + size {
        for x in x0..x0 + size {
            let i = (y as usize * w as usize + x as usize) * 3;
            rgb8.push((photo.image.data[i].clamp(0.0, 1.0) * 255.0).round() as u8);
            rgb8.push((photo.image.data[i + 1].clamp(0.0, 1.0) * 255.0).round() as u8);
            rgb8.push((photo.image.data[i + 2].clamp(0.0, 1.0) * 255.0).round() as u8);
        }
    }
    let mut cursor = Cursor::new(Vec::new());
    WebPEncoder::new_lossless(&mut cursor)
        .encode(&rgb8, size, size, image::ExtendedColorType::Rgb8)
        .map_err(|e| AlbaError::Render(format!("无损 WebP 裁片编码失败：{e}")))?;
    Ok((cursor.into_inner(), [x0, y0, size, size]))
}

pub(crate) fn export_exif(info: &RawInfo) -> alba_export::ExportExif {
    alba_export::ExportExif {
        make: Some(info.make.clone()),
        model: Some(info.model.clone()),
        lens: info.lens.clone(),
        iso: info.iso.map(|x| x.round() as u32),
        exposure_time_s: info.exposure_time_s.map(f64::from),
        f_number: info.f_number,
        focal_length_mm: info.focal_length_mm,
        captured_at: info.capture_time.clone(),
        software: Some(format!("Alba {}", env!("CARGO_PKG_VERSION"))),
    }
}

fn oriented_rgb8(rgba: &[[u8; 4]], info: &RawInfo) -> (Vec<u8>, u32, u32) {
    let [x0, y0, w, h] = info
        .extra
        .get("default_crop_xywh")
        .and_then(|v| serde_json::from_value::<[u32; 4]>(v.clone()).ok())
        .filter(|[x, y, w, h]| {
            *w > 0
                && *h > 0
                && x.saturating_add(*w) <= info.width
                && y.saturating_add(*h) <= info.height
        })
        .unwrap_or([0, 0, info.width, info.height]);
    let (ow, oh) = if matches!(info.orientation, 6 | 8) {
        (h, w)
    } else {
        (w, h)
    };
    let stride = ow as usize * 3;
    let mut rgb = vec![0; stride * oh as usize];
    // 转置按 32 行分块，连续读取 GPU 映射页并复用输出缓存行。
    rgb.par_chunks_mut(stride * 32)
        .enumerate()
        .for_each(|(block, out)| {
            let y = block as u32 * 32;
            let store = |dst: &mut [u8], sx: u32, sy: u32| {
                let c = rgba[((y0 + sy) * info.width + x0 + sx) as usize];
                dst[..3].copy_from_slice(&c[..3]);
            };
            if matches!(info.orientation, 6 | 8) {
                for x in 0..ow {
                    for (j, row) in out.chunks_exact_mut(stride).enumerate() {
                        let yy = y + j as u32;
                        let (sx, sy) = if info.orientation == 6 {
                            (yy, h - 1 - x)
                        } else {
                            (w - 1 - yy, x)
                        };
                        store(&mut row[x as usize * 3..], sx, sy);
                    }
                }
            } else {
                for (j, row) in out.chunks_exact_mut(stride).enumerate() {
                    for (x, dst) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                        let (x, y) = (x as u32, y + j as u32);
                        if info.orientation == 3 {
                            store(dst, w - 1 - x, h - 1 - y);
                        } else {
                            store(dst, x, y);
                        }
                    }
                }
            }
        });
    (rgb, ow, oh)
}

pub(crate) fn direct_jpeg(
    path: &Path,
    recipe: &AlbaEditRecipe,
    out: &Path,
    opts: &DevelopOptions,
    quality: u8,
) -> Result<Option<(PathBuf, u32, u32)>> {
    if opts.max_long_edge.is_some()
        || opts.output_domain != ColorDomain::Srgb
        || !opts.prefer_gpu
        || !is_raw_file(path)
        || extract_ai_program(recipe)?.is_some()
        || extract_optical_lab(recipe)?.is_some()
    {
        return Ok(None);
    }
    let budget = evaluate_budget(&opts.host_share);
    if !(match opts.task_class {
        TaskClass::Interactive => budget.allow_gpu_interactive,
        TaskClass::Background => budget.allow_gpu_batch,
    }) {
        return Ok(None);
    }
    let start = Instant::now();
    // 首张导出的 DX12 管线编译与文件读取、解码和本地配置发现彼此独立。
    let (sensor, device) = rayon::join(
        || load_cached_sensor(path, opts.enable_local_dcp, &opts.extra_dcp_dirs),
        shared_gpu,
    );
    let (sensor, decode) = sensor?;
    let info = &sensor.frame.info;
    if !recipe_to_postproc(recipe, info.width, info.height).is_identity() {
        return Ok(None);
    }
    let (look, strength) = load_look_cube(recipe, opts)?;
    let render = || -> Result<_> {
        let (gpu, raw) = device?;
        let working = raw.develop(
            &sensor.frame,
            &recipe.global,
            5500.,
            shot_neutral(info),
            &sensor.ops,
            false,
        )?;
        gpu.render_rgba8(&working, look.as_ref(), &recipe.global, strength, |rgba| {
            let read = start.elapsed();
            (oriented_rgb8(rgba, info), read)
        })
    };
    let Ok(((rgb, w, h), read)) = render() else {
        return Ok(None);
    };
    let converted = start.elapsed();
    let options = ExportOptions {
        format: ExportFormat::Jpeg,
        quality: quality.clamp(50, 100),
        icc: Some(
            icc::profile(ColorDomain::Srgb)?
                .encode()
                .map_err(|e| AlbaError::Render(e.to_string()))?,
        ),
        exif: Some(export_exif(info)),
        ..Default::default()
    };
    let bytes = alba_export::encode_jpeg_rgb8(&rgb, w, h, &options)?;
    let encoded = start.elapsed();
    let dst = alba_export::write_bytes_noclobber(out, &bytes)?;
    if std::env::var_os("ALBA_JPEG_TIMINGS").is_some() {
        eprintln!(
            "JPEG ms decode={decode:.1} gpu+setup={:.1} crop+rotate+rgb8={:.1} encode={:.1} write={:.1}",
            read.as_secs_f64() * 1000. - decode,
            (converted - read).as_secs_f64() * 1000.,
            (encoded - converted).as_secs_f64() * 1000.,
            (start.elapsed() - encoded).as_secs_f64() * 1000.
        );
    }
    Ok(Some((dst, w, h)))
}

/// 将已显影结果导出为 JPEG / TIFF16 / PNG16 / WebP，自动内嵌目标 ICC 色彩配置。
pub fn export_developed_photo(
    photo: &DevelopedPhoto,
    output_path: &Path,
    format: ExportFormat,
    quality: u8,
    long_edge_px: Option<u32>,
) -> Result<PathBuf> {
    let icc_bytes = icc::profile(photo.image.domain.clone())
        .ok()
        .and_then(|p| p.encode().ok());
    let opts = ExportOptions {
        format,
        quality: quality.clamp(50, 100),
        long_edge_px,
        icc: icc_bytes,
        exif: Some(export_exif(&photo.raw_info)),
        ..ExportOptions::default()
    };
    // JPEG 编码器只收 RGB8。无需缩放时直接量化，避免 45 MP 的 260 MiB RGB16 中间帧。
    if opts.format == ExportFormat::Jpeg
        && long_edge_px.is_none_or(|edge| edge >= photo.image.width.max(photo.image.height))
    {
        let bytes = alba_export::encode_jpeg_rgb8(
            &photo.to_rgb8(),
            photo.image.width,
            photo.image.height,
            &opts,
        )?;
        return alba_export::write_bytes_noclobber(output_path, &bytes);
    }
    let rgb16 = photo.to_rgb16();
    let input = RgbInput {
        width: photo.image.width,
        height: photo.image.height,
        encoding: Encoding::Display,
        samples: Samples::U16(&rgb16),
    };
    export(
        output_path,
        input,
        &opts,
        &BuiltinEncoder,
        Collision::Number,
    )
}

/// 一步完成 RAW 显影并落盘导出。
pub fn export_raw_file(
    raw_path: &Path,
    recipe: &AlbaEditRecipe,
    output_path: &Path,
    dev_opts: &DevelopOptions,
    format: ExportFormat,
    quality: u8,
    long_edge_px: Option<u32>,
) -> Result<(DevelopedPhoto, PathBuf)> {
    let developed = develop_raw_to_photo(raw_path, recipe, dev_opts)?;
    let written = export_developed_photo(&developed, output_path, format, quality, long_edge_px)?;
    Ok((developed, written))
}

/// 与 Catalog::import_file 一致，用原片的完整 BLAKE3，避免同长度、同文件头碰撞。
pub fn canonical_asset_id(path: &Path) -> Result<AssetId> {
    canonical_asset_id_cached(path)
}

fn hash_raw(path: &Path) -> Result<AssetId> {
    let mut hash = blake3::Hasher::new();
    hash.update_reader(std::fs::File::open(path).map_err(|e| AlbaError::io(path, e))?)
        .map_err(|e| AlbaError::io(path, e))?;
    Ok(AssetId::from_hash(hash.finalize()))
}

/// 三个不重叠窗口。短文件只读一次。
fn sample_raw(path: &Path, len: u64) -> Result<blake3::Hash> {
    use std::io::{Read, Seek, SeekFrom};
    const N: u64 = 16384;
    let mut file = std::fs::File::open(path).map_err(|e| AlbaError::io(path, e))?;
    let mut h = blake3::Hasher::new();
    let mut buf = [0; N as usize];
    let offsets = if len <= 3 * N {
        [0, N, 2 * N]
    } else {
        [0, (len - N) / 2, len - N]
    };
    for pos in offsets.into_iter().take_while(|&p| p < len) {
        let chunk = &mut buf[..(len - pos).min(N) as usize];
        file.seek(SeekFrom::Start(pos))
            .and_then(|_| file.read_exact(chunk))
            .map_err(|e| AlbaError::io(path, e))?;
        h.update(chunk);
    }
    Ok(h.finalize())
}

/// 路径、大小、纳秒修改时间与内容抽样均命中时无需再次读取整张原片。
pub fn canonical_asset_id_cached(path: &Path) -> Result<AssetId> {
    #[derive(serde::Serialize, serde::Deserialize, Clone)]
    struct Entry(u64, u128, AssetId, #[serde(default)] String);
    type Entries = HashMap<PathBuf, Entry>;
    static MEMORY: OnceLock<Mutex<Entries>> = OnceLock::new();
    let key = path.canonicalize().map_err(|e| AlbaError::io(path, e))?;
    let stamp = file_stamp(&key);
    if stamp.1 == 0 || key.to_str().is_none() {
        return hash_raw(&key);
    }
    let sample = sample_raw(&key, stamp.0)?.to_hex().to_string();
    let cache =
        std::env::var_os("LOCALAPPDATA").map(|p| PathBuf::from(p).join("Alba/asset_id_cache.json"));
    let read_disk = |p: &Path| -> Result<Entries> {
        match std::fs::read(p) {
            Ok(bytes) => Ok(serde_json::from_slice(&bytes)?),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Entries::new()),
            Err(e) => Err(AlbaError::io(p, e)),
        }
    };
    let memory = MEMORY.get_or_init(|| {
        Mutex::new(
            cache
                .as_deref()
                .and_then(|p| read_disk(p).ok())
                .unwrap_or_default(),
        )
    });
    if let Some(Entry(n, m, id, old)) = memory.lock().unwrap().get(&key)
        && (*n, *m) == stamp
        && *old == sample
    {
        return Ok(id.clone());
    }
    let id = hash_raw(&key)?;
    if file_stamp(&key) != stamp || sample_raw(&key, stamp.0)?.to_hex().as_str() != sample {
        return Err(AlbaError::Decode("计算资产 ID 期间原片已更改".into()));
    }
    let record = Entry(stamp.0, stamp.1, id.clone(), sample);
    if let Some(p) = cache {
        let dir = p.parent().unwrap();
        std::fs::create_dir_all(dir).map_err(|e| AlbaError::io(dir, e))?;
        let lock = alba_catalog::lock_sidecar(&p)?;
        let mut entries = read_disk(&p)?;
        entries.insert(key.clone(), record.clone());
        lock.replace(&serde_json::to_vec(&entries)?)?;
    }
    memory.lock().unwrap().insert(key, record);
    Ok(id)
}

use alba_catalog::read_sidecar as parse_sidecar;

pub fn write_sidecar_rating_flag(
    raw: &Path,
    rating: Option<u8>,
    flag: Option<i8>,
) -> Result<PathBuf> {
    write_sidecar_rating_flag_checked(raw, None, rating, flag)
}

fn checked_asset(raw: &Path, expected: Option<&AssetId>) -> Result<AssetId> {
    let actual = hash_raw(raw)?;
    if expected.is_some_and(|id| !id.as_str().is_empty() && id != &actual) {
        return Err(AlbaError::Invalid(
            "原片内容已变更（预期资产 ID 与磁盘当前文件不符），已拒绝跨片覆写".into(),
        ));
    }
    Ok(actual)
}

pub fn write_sidecar_rating_flag_checked(
    raw: &Path,
    expected_asset_id: Option<&AssetId>,
    rating: Option<u8>,
    flag: Option<i8>,
) -> Result<PathBuf> {
    let path = alba_catalog::sidecar_path_for(raw);
    let lock = alba_catalog::lock_sidecar(&path)?;
    let asset = checked_asset(raw, expected_asset_id)?;
    let mut f = lock.read_for_asset(&asset)?.unwrap_or_default();
    f.asset_id = asset;
    f.file_name = raw
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    if let Some(r) = rating {
        f.rating = r.min(5).into();
    }
    if let Some(v) = flag {
        f.flag = v.clamp(-1, 1).into();
    }
    lock.replace(&serde_json::to_vec_pretty(&f)?)?;
    Ok(path)
}

pub fn read_sidecar_file(raw_path: &Path) -> Result<Option<alba_catalog::SidecarFile>> {
    let path = alba_catalog::sidecar_path_for(raw_path);
    match parse_sidecar(&path) {
        Err(AlbaError::Io { source, .. }) if source.kind() == std::io::ErrorKind::NotFound => {
            Ok(None)
        }
        other => other.map(Some),
    }
}

pub fn read_sidecar_head_recipe(path: &Path) -> Result<AlbaEditRecipe> {
    let f = if path
        .extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("json"))
    {
        parse_sidecar(path)?
    } else {
        let f = parse_sidecar(&alba_catalog::sidecar_path_for(path))?;
        let id = canonical_asset_id_cached(path)?;
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        if f.conflicting_asset(name, &id).is_some() {
            return Err(AlbaError::NotFound("侧车归属与当前原片不符".into()));
        }
        f
    };
    let mut active = f
        .recipes
        .into_iter()
        .rev()
        .filter(|r| !f.trashed.contains_key(r.recipe_id.as_str()));
    let last = active
        .next()
        .ok_or_else(|| AlbaError::NotFound("侧车没有可用的修订".into()))?;
    if f.head_recipe_id.as_ref() == Some(&last.recipe_id) {
        return Ok(last);
    }
    Ok(active
        .find(|r| Some(&r.recipe_id) == f.head_recipe_id.as_ref())
        .unwrap_or(last))
}

pub fn branch_from_head(path: &Path, prefix: &str) -> Result<AlbaEditRecipe> {
    let mut r = match read_sidecar_head_recipe(path) {
        Ok(mut head) => {
            head.parent_recipe_id = Some(head.recipe_id.clone());
            head
        }
        Err(AlbaError::Io { source, .. }) if source.kind() == std::io::ErrorKind::NotFound => {
            AlbaEditRecipe::default()
        }
        Err(AlbaError::NotFound(_)) => AlbaEditRecipe::default(),
        Err(e) => return Err(e),
    };
    r.recipe_id = new_recipe_id(prefix);
    Ok(r)
}
pub fn new_recipe_id(prefix: &str) -> RecipeId {
    RecipeId::new(format!("{prefix}_{}", uuid::Uuid::new_v4().simple()))
}

pub fn write_sidecar_atomic(raw_path: &Path, recipe: &AlbaEditRecipe) -> Result<PathBuf> {
    write_sidecar_branch_atomic(raw_path, recipe).map(|(path, _)| path)
}

/// 同一路径的读取、合并、原子替换在同一临界区内。不同原片可并行保存。
pub fn write_sidecar_branch_atomic(
    raw_path: &Path,
    recipe: &AlbaEditRecipe,
) -> Result<(PathBuf, RecipeId)> {
    let mut saved = recipe.clone();
    let sidecar = save_revision(raw_path, &mut saved)?;
    Ok((sidecar, saved.recipe_id))
}

pub(crate) fn save_revision(raw_path: &Path, recipe: &mut AlbaEditRecipe) -> Result<PathBuf> {
    save_checked(raw_path, None, recipe, true, None)?;
    Ok(alba_catalog::sidecar_path_for(raw_path))
}

const WRITE_GUARD_KEY: &str = "_alba_write_guard";

/// 客户端顺序、原生入口顺序，以及读取该分支时的磁盘修订。
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SidecarWriteGuard {
    pub session_id: String,
    pub write_seq: u64,
    pub process_session_id: Option<String>,
    pub process_write_seq: Option<u64>,
    pub expected_branch_revision: Option<u64>,
}

impl SidecarWriteGuard {
    /// 保留入口领到的进程票，附上客户端自己的会话与序号。
    pub fn with_client(mut self, session_id: String, write_seq: u64) -> Self {
        self.session_id = session_id;
        self.write_seq = write_seq;
        self
    }

    /// 给显式客户端请求附上本次原生入口的票号。
    pub fn with_process_guard(mut self, process: Self) -> Self {
        self.process_session_id = process.process_session_id;
        self.process_write_seq = process.process_write_seq;
        self
    }

    /// 指定此编辑所基于的磁盘修订。
    pub fn with_expected_revision(mut self, revision: u64) -> Self {
        self.expected_branch_revision = Some(revision);
        self
    }

    fn stale_against(&self, disk: &Self, revision: u64) -> bool {
        let same_client = self.session_id == disk.session_id;
        let stale_client = same_client && self.write_seq <= disk.write_seq;
        let stale_process = self.process_session_id.is_some()
            && self.process_session_id == disk.process_session_id
            && self
                .process_write_seq
                .zip(disk.process_write_seq)
                .is_some_and(|(new, old)| new <= old);
        let stale_base = !same_client
            && self
                .expected_branch_revision
                .is_some_and(|base| base < revision);
        stale_client || stale_process || stale_base
    }
}

/// 旧版侧车尚未记录修订，读取为零。
pub fn sidecar_branch_revision(recipe: &AlbaEditRecipe) -> u64 {
    recipe
        .extra
        .get(WRITE_GUARD_KEY)
        .and_then(|value| value["branch_revision"].as_u64())
        .unwrap_or_default()
}

/// 在文件锁内确定的实际分支和修订。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SidecarWriteStatus {
    Written {
        recipe_id: String,
        branch_revision: u64,
    },
    StaleIgnored {
        recipe_id: String,
        applied_seq: u64,
        branch_revision: u64,
    },
}

/// 在保存入口、复制历史或派发后台任务之前领号。只有原子替换成功的票号才会生效。
pub fn next_process_write_guard() -> SidecarWriteGuard {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SESSION: OnceLock<String> = OnceLock::new();
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let write_seq = NEXT.fetch_add(1, Ordering::Relaxed);
    let id = SESSION.get_or_init(|| uuid::Uuid::new_v4().to_string());
    SidecarWriteGuard {
        session_id: id.clone(),
        write_seq,
        process_session_id: Some(id.clone()),
        process_write_seq: Some(write_seq),
        expected_branch_revision: None,
    }
}

/// 在锁内核对原片身份。传入 None 保留旧版按路径保存的语义。
pub fn write_sidecar_recipe_checked(
    raw_path: &Path,
    expected_asset_id: Option<&AssetId>,
    recipe: &AlbaEditRecipe,
    set_as_active: bool,
) -> Result<PathBuf> {
    write_sidecar_recipe_guarded(
        raw_path,
        expected_asset_id.map(AssetId::as_str),
        recipe,
        set_as_active,
        None,
    )?;
    Ok(alba_catalog::sidecar_path_for(raw_path))
}

/// 同一原片、分支内，按客户端序号、进程票号和读取修订判旧。
pub fn write_sidecar_recipe_guarded(
    raw_path: &Path,
    expected_asset_id: Option<&str>,
    recipe: &AlbaEditRecipe,
    make_head: bool,
    guard: Option<&SidecarWriteGuard>,
) -> Result<SidecarWriteStatus> {
    // 直接调用引擎的旧客户端可能只提供 UI 序号，也必须在复制配方前领进程票。
    let guard = guard.cloned().map(|g| {
        if g.process_session_id.is_some() && g.process_write_seq.is_some() {
            g
        } else {
            g.with_process_guard(next_process_write_guard())
        }
    });
    save_checked(
        raw_path,
        expected_asset_id.map(AssetId::new).as_ref(),
        &mut recipe.clone(),
        make_head,
        guard,
    )
}

fn save_checked(
    raw_path: &Path,
    expected_asset_id: Option<&AssetId>,
    recipe: &mut AlbaEditRecipe,
    set_as_active: bool,
    guard: Option<SidecarWriteGuard>,
) -> Result<SidecarWriteStatus> {
    use alba_catalog::{now_ms, sidecar_path_for};
    let sidecar = sidecar_path_for(raw_path);
    let lock = alba_catalog::lock_sidecar(&sidecar)?;
    let asset = checked_asset(raw_path, expected_asset_id)?;
    let mut file = lock.read_for_asset(&asset)?.unwrap_or_default();
    // 无条件写入（如 CLI）以拿锁为提交顺序，也要推进分支修订。
    let incoming = guard.unwrap_or_else(next_process_write_guard);
    // 先按请求的分支号判旧，再处理保留号和分支冲突。迟到的写入也不能借换号抢走 HEAD。
    if let Some(old) = file
        .recipes
        .iter()
        .find(|r| r.recipe_id == recipe.recipe_id)
        && let Some(value) = old.extra.get(WRITE_GUARD_KEY)
        && let Ok(disk) = SidecarWriteGuard::deserialize(value)
        && incoming.stale_against(&disk, sidecar_branch_revision(old))
    {
        return Ok(SidecarWriteStatus::StaleIgnored {
            recipe_id: old.recipe_id.as_str().to_owned(),
            applied_seq: disk.write_seq,
            branch_revision: sidecar_branch_revision(old),
        });
    }
    file.asset_id = asset.clone();
    file.file_name = raw_path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    for r in &mut file.recipes {
        r.asset_id = asset.clone();
    }
    let id = recipe.recipe_id.as_str();
    let same_branch = recipe.asset_id == asset
        && file.recipes.iter().any(|r| {
            r.recipe_id == recipe.recipe_id && r.parent_recipe_id == recipe.parent_recipe_id
        });
    if id.is_empty()
        || file.trashed.contains_key(id)
        || (!same_branch
            && (matches!(
                id,
                "cli_dev"
                    | "ui_active"
                    | "batch_ai_v1"
                    | "match_look_v1"
                    | "ml_0"
                    | "optical_v1"
                    | "ai_v1"
                    | "ai_root"
                    | "cli_film"
                    | "mcp_ai"
                    | "mcp_opt"
                    | "remote_redev"
            ) || (file.recipes.iter().any(|r| r.recipe_id == recipe.recipe_id))))
    {
        recipe.recipe_id = new_recipe_id("edit");
    }
    recipe.asset_id = asset;
    const CONTROLLED: [&str; 6] = [
        "ui_optical_lab",
        "optical_lab",
        "ai_program",
        "storyboard_steps",
        "storyboard_index",
        "storyboard_baseline",
    ];
    let existing = file
        .recipes
        .iter_mut()
        .find(|r| r.recipe_id == recipe.recipe_id);
    let recipe_id = recipe.recipe_id.as_str().to_owned();
    // 外部配方可能是从另一个分支复制的，不能让它携带或回滚内部票号。
    recipe.extra.remove(WRITE_GUARD_KEY);
    if let Some(old) = existing.as_deref() {
        for (k, v) in &old.extra {
            recipe.extra.entry(k.clone()).or_insert_with(|| v.clone());
        }
    }
    let branch_revision = existing
        .as_deref()
        .map_or(0, sidecar_branch_revision)
        .checked_add(1)
        .ok_or_else(|| AlbaError::Store("分支修订号已用尽".into()))?;
    recipe.extra.insert(
        WRITE_GUARD_KEY.into(),
        serde_json::json!({
            "branch_revision": branch_revision,
            "session_id": incoming.session_id,
            "write_seq": incoming.write_seq,
            "process_session_id": incoming.process_session_id,
            "process_write_seq": incoming.process_write_seq,
        }),
    );
    recipe
        .extra
        .retain(|k, v| !v.is_null() || !CONTROLLED.contains(&k.as_str()));
    if let Some(existing) = existing {
        *existing = recipe.clone();
    } else {
        file.recipes.push(recipe.clone());
    }
    file.created_at_ms
        .entry(recipe.recipe_id.as_str().to_owned())
        .or_insert_with(now_ms);
    file.trashed.remove(recipe.recipe_id.as_str());
    if set_as_active {
        file.head_recipe_id = Some(recipe.recipe_id.clone());
    }

    lock.replace(&serde_json::to_vec_pretty(&file)?)?;
    Ok(SidecarWriteStatus::Written {
        recipe_id,
        branch_revision,
    })
}

/// 目录入库只探测元数据。DateTimeOriginal 缺时不以文件修改时间冒充拍摄时间。
pub fn import_catalog_dir(
    catalog: &mut alba_catalog::Catalog,
    dir: &Path,
    extensions: &[&str],
) -> Result<Vec<alba_catalog::AssetRecord>> {
    catalog.import_dir_with_info(dir, extensions, |path| {
        let info = FlashRawDecoder.probe(path).ok()?;
        let time = info.capture_time.as_deref().and_then(|dt| {
            let sub = dt.split_once('.').map(|(_, digits)| digits);
            alba_masterlab::parse_exif_capture_ms(
                dt,
                sub,
                info.extra
                    .get("offset_time_original")
                    .and_then(|v| v.as_str()),
            )
        });
        Some((info, time))
    })
}

/// 扫描结果单条摘要。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScannedRawItem {
    pub path: PathBuf,
    pub filename: String,
    pub size_bytes: u64,
    pub score: f32,
    pub pick: String,
    pub sharpness_focus: f32,
    pub clipped_highlights_pct: [f32; 3],
    pub crushed_shadows_pct: [f32; 3],
    pub burst_group: Option<String>,
    pub notes: Vec<String>,
}

/// 文件夹高速扫描与零解码选片结果。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FolderScanSummary {
    pub folder: PathBuf,
    pub total_raws: usize,
    pub elapsed_ms: f64,
    pub avg_ms_per_photo: f64,
    pub burst_groups: usize,
    pub items: Vec<ScannedRawItem>,
}

fn collect_raw_files(dir: &Path, recursive: bool, out: &mut Vec<PathBuf>) -> Result<()> {
    let entries = std::fs::read_dir(dir).map_err(|e| AlbaError::io(dir, e))?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if recursive {
                let _ = collect_raw_files(&path, true, out);
            }
        } else if is_raw_file(&path) {
            out.push(path);
        }
    }
    Ok(())
}

/// 极速零 RAW 解码扫描并选片整个文件夹（实测约 4 ms/张）。
pub fn scan_and_cull_folder(dir: &Path, recursive: bool) -> Result<FolderScanSummary> {
    let t0 = Instant::now();
    let mut paths = Vec::new();
    collect_raw_files(dir, recursive, &mut paths)?;
    paths.sort();

    if paths.is_empty() {
        return Ok(FolderScanSummary {
            folder: dir.to_path_buf(),
            total_raws: 0,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            avg_ms_per_photo: 0.0,
            burst_groups: 0,
            items: Vec::new(),
        });
    }

    let batch: CullBatchResult = cull_raw_batch(&paths, &CullPipelineConfig::default())?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let total_raws = batch.items.len();
    let avg_ms_per_photo = elapsed_ms / total_raws.max(1) as f64;
    let items = paths
        .into_iter()
        .zip(batch.items)
        .map(|(path, it)| {
            let size_bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            let filename = path
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or(it.label);
            ScannedRawItem {
                path,
                filename,
                size_bytes,
                score: it.report.score,
                pick: serde_json::to_string(&it.report.pick)
                    .unwrap_or_else(|_| "unrated".into())
                    .trim_matches('"')
                    .to_owned(),
                sharpness_focus: it.report.sharpness_focus,
                clipped_highlights_pct: it.report.clipped_highlights_pct,
                crushed_shadows_pct: it.report.crushed_shadows_pct,
                burst_group: it.report.burst_group,
                notes: it.report.notes,
            }
        })
        .collect();

    Ok(FolderScanSummary {
        folder: dir.to_path_buf(),
        total_raws,
        elapsed_ms,
        avg_ms_per_photo,
        burst_groups: batch.bursts.len(),
        items,
    })
}

/// 用任意参考图片对目标 RAW 执行纯 Rust OkLab Match Look，生成可继续微调的相对白盒配方。
pub fn match_look_raw_with_reference(
    raw_path: &Path,
    reference_image_path: &Path,
) -> Result<(AlbaEditRecipe, MatchLookResult)> {
    let neutral = AlbaEditRecipe::new(AssetId::new("match_look"), RecipeId::new("ml_0"));
    let dev = develop_raw_to_photo(
        raw_path,
        &neutral,
        &DevelopOptions {
            max_long_edge: Some(256),
            prefer_gpu: false,
            ..DevelopOptions::default()
        },
    )?;
    let src_rgb8 = dev.to_rgb8();

    let ref_img = image::open(reference_image_path)
        .map_err(|e| AlbaError::Decode(format!("读取参考图失败：{e}")))?
        .thumbnail(256, 256)
        .to_rgb8();
    let (rw, rh) = ref_img.dimensions();
    let ref_rgb: RgbImage = ref_img;

    let result = solve_match_look(
        &src_rgb8,
        dev.image.width,
        dev.image.height,
        ref_rgb.as_raw(),
        rw,
        rh,
    );

    let mut out = AlbaEditRecipe::new(
        AssetId::new(raw_path.to_string_lossy().to_string()),
        new_recipe_id("match_look"),
    );
    out.label = format!(
        "Match Look: {}",
        reference_image_path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "参考图".into())
    );
    out.global = result.delta_params.clone();
    out.provenance.author = alba_model::EditAuthor::MatchLook;
    out.provenance.tool = format!("alba {}", env!("CARGO_PKG_VERSION"));
    out.provenance.preset_ref = Some(reference_image_path.to_string_lossy().into_owned());
    Ok((out, result))
}

#[cfg(test)]
mod resize_tests {
    use super::*;
    #[test]
    fn area_includes_corners_and_fractional_pixels() {
        for (width, height, edge, expect) in [(4, 4, 1, vec![1. / 16.]), (5, 1, 2, vec![0.4, 0.])] {
            let mut data = vec![0.; (width * height * 3) as usize];
            data[0] = 1.;
            let image = resize_image_f32_if_needed(
                ImageF32 {
                    width,
                    height,
                    domain: ColorDomain::LinearRec2020,
                    data,
                },
                edge,
            );
            assert_eq!(
                image.data.iter().step_by(3).copied().collect::<Vec<_>>(),
                expect
            );
        }
    }
}
