//! Alba（晨曦）纯无头 CLI（`alba`）。
//!
//! 与桌面界面（`alba-desktop`）和 MCP 服务（`alba-mcp`）共用 `alba-app` 单一权威引擎。

use std::path::{Path, PathBuf};
use std::time::Instant;

use alba_app::{
    AlbaStudioCommandExecutor, AlbaWorkflow, DevelopOptions, OpticalLabConfig, StackMode,
    TasteBias, calibrate_raw_sliders, compose_best_moment, compose_depth_parallax,
    compose_double_exposure, compose_focus_stack, compose_freeform_layers,
    compose_generative_super_fusion, compose_material_transfer, compose_multi_ref_style,
    compose_retarget, compose_simple_grid, compose_story_collage, compose_super_res,
    compose_temporal_blend, curate_story_files, develop_raw_to_photo, export_raw_pro,
    export_ultra_hdr_raw, harmonize_series_files, is_raw_file, match_look_raw_with_reference,
    merge_raws_hdr, reverse_grade_from_path, run_ai_batch_folder, run_ai_darkroom_edit,
    run_hetero_batch_raws, run_optical_lab_file, run_workflow_on_file, scan_and_cull_folder,
    soft_proof_file, stack_raws_denoise, start_watch_folder_darkroom, stitch_raws_panorama,
    write_sidecar_atomic,
};
use alba_llm::{CancellationToken, LlmSettings, ModelSlotRole, build_provider, detect_executors};
use alba_model::{AlbaEditRecipe, AssetId, ColorDomain, RawDecoder, RecipeId, ToneMapper};
use alba_raw::FlashRawDecoder;
use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};

#[derive(Args)]
struct DevelopArgs {
    /// RAW 原片路径（只读）
    file: PathBuf,
    /// 输出图片路径（.jpg / .tif / .png / .webp / .psd / .avif / .exr）
    #[arg(short, long)]
    out: PathBuf,
    /// 显式选择导出编码（如 exr32、exr16、avif-pq）；默认按扩展名推断。
    #[arg(long)]
    format: Option<String>,
    /// 可选现有 `.alba.json` 配方文件
    #[arg(long)]
    recipe: Option<PathBuf>,
    /// 曝光补偿（EV）
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    exposure: f32,
    /// 对比度（-100..100）
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    contrast: f32,
    /// 高光（-100..100）
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    highlights: f32,
    /// 阴影（-100..100）
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    shadows: f32,
    /// 白色（-100..100）
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    whites: f32,
    /// 黑色（-100..100）
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    blacks: f32,
    /// 自然饱和度（-100..100）
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    vibrance: f32,
    /// 饱和度（-100..100）
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    saturation: f32,
    /// 清晰度（-100..100，保边中尺度反差）
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    clarity: f32,
    /// 纹理（-100..100，微反差/柔化）
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    texture: f32,
    /// 物理暗通道去雾（-100..100）
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    dehaze: f32,
    /// 明度降噪（0..100）
    #[arg(long, default_value_t = 0.0)]
    denoise_luma: f32,
    /// 色度降噪（0..100）
    #[arg(long, default_value_t = 0.0)]
    denoise_color: f32,
    /// 边缘锐化强度（0..150）
    #[arg(long, default_value_t = 0.0)]
    sharpen: f32,
    /// 锐化结构遮罩（0..100，保护天空平坦区）
    #[arg(long, default_value_t = 25.0)]
    sharpen_masking: f32,
    /// 裁切后暗角（-100..100）
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    vignette: f32,
    /// 银盐胶片颗粒（0..100）
    #[arg(long, default_value_t = 0.0)]
    grain: f32,
    /// 水平拉直角度（-45..45，顺时针为正）
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    straighten: f32,
    /// 垂直梯形透视校正（-100..100）
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    vertical_keystone: f32,
    /// 水平梯形透视校正（-100..100）
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    horizontal_keystone: f32,
    /// 旋转/透视后自动内接去黑边
    #[arg(long)]
    auto_inscribe: bool,
    /// 色调映射（agx / sigmoid / filmic / neutral）
    #[arg(long,value_parser=["agx","sigmoid","filmic","neutral"])]
    tone_mapper: Option<String>,
    /// AVIF 位深（默认 10）
    #[arg(long,value_parser=["8","10"])]
    bit_depth: Option<String>,
    /// 输出色彩空间（srgb / display-p3 / adobe-rgb / prophoto）
    #[arg(long, default_value = "srgb")]
    color_space: String,
    /// 可选 `.cube` 3D LUT 文件与强度（0..1）
    #[arg(long)]
    lut: Option<PathBuf>,
    #[arg(long, default_value_t = 1.0)]
    lut_strength: f32,
    /// 限制输出长边像素（默认全分辨率）
    #[arg(long)]
    max_edge: Option<u32>,
    /// 质量（50..100，仅 JPEG/WebP/AVIF）
    #[arg(long, default_value_t = 92)]
    quality: u8,
    /// 强制走 CPU f32 数学基准管线（不走 GPU）
    #[arg(long)]
    cpu: bool,
    /// 同时落盘 `.alba.json` 侧车
    #[arg(long)]
    save_sidecar: bool,
}

#[derive(Parser)]
#[command(
    name = "alba",
    version,
    about = "Alba（晨曦）· 高速 Rust + 场景线性色彩科学 + 全源大模型 RAW 后期无头命令行"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// 只读探查单张 RAW 的传感器、黑白电平、镜头畸变与内嵌预览信息
    Probe {
        /// RAW 文件路径（原片只读）
        file: PathBuf,
    },
    /// 极速零解码扫描并选片整个 RAW 文件夹（锐度、溢出、连拍分组）
    Cull {
        /// 包含 RAW 的目录路径（只读）
        folder: PathBuf,
        /// 是否递归扫描子目录
        #[arg(long)]
        recursive: bool,
        /// 输出完整 JSON 报告路径（可选）
        #[arg(long)]
        json: Option<PathBuf>,
    },
    /// 显影并导出单张 RAW（支持 GPU/CPU、全套专业后期算子、自动本机 .dcp、.cube LUT 与 .alba.json 配方）
    Develop(Box<DevelopArgs>),
    /// 现场采样当前 RAW 的 MonetGPT 滑块物理效果标定表（Markdown）
    Calibrate {
        /// RAW 原片路径（只读）
        file: PathBuf,
    },
    /// 纯 Rust OkLab 单参考图动态 Match Look 反推相对白盒配方
    MatchLook {
        /// 目标 RAW 原片路径
        raw: PathBuf,
        /// 参考图片路径（任意 JPEG/PNG/WebP）
        #[arg(long)]
        reference: PathBuf,
        /// 可选导出配方 JSON 路径
        #[arg(short, long)]
        out: Option<PathBuf>,
    },
    /// 只读探测本机 Magpie / 本地网关可用模型与 Claude/Codex/Antigravity/Pi 执行器
    AiProbe {
        /// 可选自定义 OpenAI 兼容网关地址（默认 http://127.0.0.1:3425/v1）
        #[arg(long)]
        gateway: Option<String>,
    },
    /// 调用云端/本地网关大模型全权限看图调修单张 RAW 并可选导出成片
    AiEdit {
        /// RAW 原片路径
        file: PathBuf,
        /// 自然语言调色需求
        #[arg(short, long)]
        prompt: String,
        /// 使用的角色插槽（darkroom_master / fast_copilot / batch_cull_tagger / aesthetic_reviewer）
        #[arg(long, default_value = "fast_copilot")]
        slot: String,
        /// 可选覆盖模型 ID（例如 opencode-go/deepseek-v4.1-flash）
        #[arg(long)]
        model: Option<String>,
        /// 可选导出最终成片路径
        #[arg(short, long)]
        out: Option<PathBuf>,
        /// 保存 `.alba.json` 侧车
        #[arg(long)]
        save_sidecar: bool,
    },
    /// 后台无头静默批量托管：整批 RAW 断点续跑，全自动看图调修并落盘配方
    AiBatch {
        /// 包含 RAW 的目录路径
        folder: PathBuf,
        /// 批量修图目标
        #[arg(short, long)]
        prompt: String,
        /// 断点续跑检查点 JSON 路径
        #[arg(long)]
        checkpoint: PathBuf,
        /// 可选每张过程 JSONL 日志目录
        #[arg(long)]
        log_dir: Option<PathBuf>,
        /// 最多处理前 N 张（便于小批量试跑）
        #[arg(long)]
        limit: Option<usize>,
        /// 有界并发数
        #[arg(long, default_value_t = 2)]
        concurrency: usize,
        /// 角色插槽
        #[arg(long, default_value = "batch_cull_tagger")]
        slot: String,
        /// 可选覆盖模型 ID
        #[arg(long)]
        model: Option<String>,
        /// 同步保存 `.alba.json` 侧车
        #[arg(long)]
        save_sidecar: bool,
    },
    /// 对任意真实 RAW 文件夹跑端到端速度与画质基准评测（只读原片）
    Bench {
        /// 包含 RAW 的目录路径（例如 ./raws）
        folder: PathBuf,
        /// 抽样显影张数（选片扫全目录，显影抽样前 N 张）
        #[arg(long, default_value_t = 3)]
        develop_samples: usize,
        /// 强制 CPU 对拍
        #[arg(long)]
        cpu: bool,
    },
    /// 启动多端协同配对与手机随手分享品味同步服务（Android / iPhone / `/share` 网页）
    SyncServer {
        /// 监听地址（默认仅回环；局域网手机直连可传 0.0.0.0:8787）
        #[arg(long, default_value = "127.0.0.1:8787")]
        bind: String,
        /// 持久化数据目录（存放配对令牌、灵感原图与缩略图）
        #[arg(long, default_value = "alba-data")]
        data: PathBuf,
        /// 启动时开启配对并立即打印 5 分钟有效的 6 位一次性配对码
        #[arg(long)]
        pair: bool,
        /// 运行在反向代理（如 NAS / HTTPS 网关）之后
        #[arg(long)]
        proxy: bool,
        /// 反向代理保留的路径前缀（例如 /alba）
        #[arg(long, default_value = "")]
        prefix: String,
        /// 授权指定已配对设备 ID 为管理端
        #[arg(long)]
        admin: Option<String>,
        /// 启用电脑端多模态大模型异步提取手机分享图的 StyleCard 品味卡片
        #[arg(long)]
        ai_analyzer: bool,
        /// 品味分析使用的模型插槽（默认 darkroom_master）
        #[arg(long, default_value = "darkroom_master")]
        slot: String,
        /// 可选覆盖品味分析模型 ID
        #[arg(long)]
        model: Option<String>,
    },
    /// 只读批量导入存量预设库（.xmp / .cube / presets.json）进 SQLite WAL 图库
    ImportPresets {
        /// 存量预设库目录路径
        library_dir: PathBuf,
        /// 目标 SQLite 图库路径
        #[arg(long, default_value = "alba-catalog.db")]
        catalog: PathBuf,
    },
    /// 多帧包围曝光 HDR 去鬼影合成（支持导出 .exr / .psd / .avif / .jpg）
    HdrMerge {
        /// 2 张及以上 RAW 原片路径
        #[arg(required = true)]
        files: Vec<PathBuf>,
        /// 输出路径（.exr / .jpg / .psd / .avif）
        #[arg(short, long)]
        out: PathBuf,
        /// 限制长边像素（默认全分辨率）
        #[arg(long)]
        max_edge: Option<u32>,
    },
    /// 多帧广角全景无缝接片（自动曝光补偿 + 多频金字塔融合 + 自动裁边）
    PanoStitch {
        /// 2 张及以上重叠 RAW 原片路径
        #[arg(required = true)]
        files: Vec<PathBuf>,
        /// 输出路径（.jpg / .psd / .exr）
        #[arg(short, long)]
        out: PathBuf,
        #[arg(long)]
        max_edge: Option<u32>,
    },
    /// 多帧连拍堆栈降噪（sigma / mean / median）
    StackDenoise {
        /// 2 张及以上连拍 RAW 原片路径
        #[arg(required = true)]
        files: Vec<PathBuf>,
        /// 输出路径
        #[arg(short, long)]
        out: PathBuf,
        /// 堆栈模式（sigma / mean / median，默认 sigma）
        #[arg(long, default_value = "sigma")]
        mode: String,
        #[arg(long)]
        max_edge: Option<u32>,
    },
    /// 「千图千面」超人类 AI 程序化高速异质化并行批修（为每张 RAW 定制专属风格与 AiProgram）
    HeteroBatch {
        /// RAW 文件夹路径（只读）
        folder: PathBuf,
        /// 成片输出目录
        #[arg(short, long)]
        out_dir: PathBuf,
        /// 风格多样性 0.0..1.0（默认 0.85）
        #[arg(long, default_value_t = 0.85)]
        diversity: f32,
        /// 品味冷暖倾向 -1..1
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        warmth: f32,
        /// 品味反差倾向 -1..1
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        contrast: f32,
        /// 品味氛围强度 -1..1
        #[arg(long, default_value_t = 0.2, allow_hyphen_values = true)]
        atmosphere: f32,
        #[arg(long, default_value_t = 2048)]
        max_edge: u32,
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long)]
        save_sidecar: bool,
    },
    /// 4 阶多图创意拼图与超越极限融合（grid/hstrip/vstrip/story/double-exposure/freeform/focus-stack/temporal/super-fusion/super-res/retarget/best-moment/multi-style/parallax）
    Compose {
        /// 操作类型（grid / hstrip / vstrip / story / double-exposure / freeform / focus-stack / star-trails / nd1000 / time-slice / strobe / super-fusion / super-res / retarget / best-moment / multi-style / parallax）
        #[arg(long)]
        op: String,
        /// 输入图片路径列表（RAW 或 JPEG/PNG/WebP 均可）
        #[arg(required = true)]
        files: Vec<PathBuf>,
        /// 输出文件（parallax 模式为输出目录）
        #[arg(short, long)]
        out: PathBuf,
        #[arg(long, default_value_t = 2)]
        rows: u32,
        #[arg(long, default_value_t = 2)]
        cols: u32,
        #[arg(long)]
        mode: Option<String>,
        #[arg(long)]
        title: Option<String>,
        #[arg(long)]
        watermark: Option<String>,
        #[arg(long)]
        strength: Option<f32>,
        #[arg(long)]
        width: Option<u32>,
        #[arg(long)]
        height: Option<u32>,
        #[arg(long, default_value_t = 8)]
        frames: usize,
        #[arg(long)]
        max_edge: Option<u32>,
    },
    /// 光学物理与三层卤化银胶片化学实验（portra400 / velvia50 / cinestill800t / hp5 / alba_dawn200 + 线性散景 + 2×变形炫光）
    FilmLab {
        file: PathBuf,
        #[arg(short, long)]
        out: PathBuf,
        #[arg(long, default_value = "alba_dawn200")]
        preset: String,
        #[arg(long)]
        bokeh: Option<String>,
        #[arg(long, default_value_t = 10.0)]
        bokeh_radius: f32,
        #[arg(long)]
        flare: Option<String>,
        #[arg(long)]
        halation: bool,
        #[arg(long)]
        max_edge: Option<u32>,
        #[arg(long)]
        save_sidecar: bool,
    },
    /// 深度白盒逆向调色（DeepReverseGrade：从任意参考成片反推可编辑 AlbaEditRecipe）
    ReverseGrade {
        reference: PathBuf,
        /// 可选成对源图（提供时进行精确逐像素成对反演）
        #[arg(long)]
        source: Option<PathBuf>,
        /// 将反演出的白盒配方保存为 JSON（不覆盖已有文件）
        #[arg(short, long)]
        out_recipe: Option<PathBuf>,
    },
    /// 跨机位组图光影连续性统一（Huber 鲁棒曝光/白平衡/反差/黑位对齐）
    SeriesMatch {
        #[arg(required = true)]
        files: Vec<PathBuf>,
        #[arg(long)]
        reference_index: Option<usize>,
        #[arg(long)]
        save_sidecars: bool,
    },
    /// 智能叙事自动策展（连拍去重 + 开篇大景→细节过渡→色彩高潮→静谧收尾排序）
    Curate {
        #[arg(required = true)]
        files: Vec<PathBuf>,
        #[arg(short = 'k', long, default_value_t = 9)]
        count: usize,
    },
    /// 实时目标色域/印刷软打样与超色域警告检测
    SoftProof {
        file: PathBuf,
        #[arg(long, default_value = "print")]
        target: String,
        #[arg(short, long)]
        out_warning: Option<PathBuf>,
        #[arg(long)]
        max_edge: Option<u32>,
    },
    /// 导出 ISO 21496-1 / XMP MPF Ultra HDR Gain Map JPEG（HDR 屏点亮，SDR 屏 100% 兼容）
    UltraHdr {
        file: PathBuf,
        #[arg(short, long)]
        out: PathBuf,
        #[arg(long, default_value_t = 94)]
        quality: u8,
        #[arg(long)]
        max_edge: Option<u32>,
    },
    /// 四端统一确定性 `.alba-flow.json` 工作流执行
    RunFlow {
        flow: PathBuf,
        file: PathBuf,
        #[arg(short, long)]
        out: PathBuf,
        #[arg(long)]
        max_edge: Option<u32>,
        #[arg(long)]
        save_sidecar: bool,
    },
    /// 联机拍摄与热文件夹全自动暗房（监控新 RAW 写入稳定后自动显影出片，Ctrl+C 优雅退出）
    WatchFolder {
        input_dir: PathBuf,
        #[arg(short, long)]
        out_dir: PathBuf,
        #[arg(long)]
        flow: Option<PathBuf>,
        #[arg(long)]
        include_existing: bool,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Probe { file } => cmd_probe(file),
        Commands::Cull {
            folder,
            recursive,
            json,
        } => cmd_cull(folder, recursive, json),
        Commands::Develop(args) => cmd_develop(*args),
        Commands::Calibrate { file } => cmd_calibrate(file),
        Commands::MatchLook {
            raw,
            reference,
            out,
        } => cmd_match_look(raw, reference, out),
        Commands::AiProbe { gateway } => cmd_ai_probe(gateway).await,
        Commands::AiEdit {
            file,
            prompt,
            slot,
            model,
            out,
            save_sidecar,
        } => cmd_ai_edit(file, prompt, slot, model, out, save_sidecar).await,
        Commands::AiBatch {
            folder,
            prompt,
            checkpoint,
            log_dir,
            limit,
            concurrency,
            slot,
            model,
            save_sidecar,
        } => {
            cmd_ai_batch(
                folder,
                prompt,
                checkpoint,
                log_dir,
                limit,
                concurrency,
                slot,
                model,
                save_sidecar,
            )
            .await
        }
        Commands::Bench {
            folder,
            develop_samples,
            cpu,
        } => cmd_bench(folder, develop_samples, cpu),
        Commands::SyncServer {
            bind,
            data,
            pair,
            proxy,
            prefix,
            admin,
            ai_analyzer,
            slot,
            model,
        } => {
            cmd_sync_server(
                bind,
                data,
                pair,
                proxy,
                prefix,
                admin,
                ai_analyzer,
                slot,
                model,
            )
            .await
        }
        Commands::ImportPresets {
            library_dir,
            catalog,
        } => cmd_import_presets(library_dir, catalog),
        Commands::HdrMerge {
            files,
            out,
            max_edge,
        } => {
            let res = merge_raws_hdr(&files, &out, max_edge)?;
            println!(
                "{} | 耗时 {:.1} ms → {}",
                res.summary,
                res.elapsed_ms,
                res.output_path.display()
            );
            Ok(())
        }
        Commands::PanoStitch {
            files,
            out,
            max_edge,
        } => {
            let res = stitch_raws_panorama(&files, &out, max_edge)?;
            println!(
                "{} | 耗时 {:.1} ms → {}",
                res.summary,
                res.elapsed_ms,
                res.output_path.display()
            );
            Ok(())
        }
        Commands::StackDenoise {
            files,
            out,
            mode,
            max_edge,
        } => {
            let m = match mode.to_ascii_lowercase().as_str() {
                "mean" => StackMode::Mean,
                "median" => StackMode::Median,
                _ => StackMode::SIGMA_CLIPPED,
            };
            let res = stack_raws_denoise(&files, &out, m, max_edge)?;
            println!(
                "{} | 耗时 {:.1} ms → {}",
                res.summary,
                res.elapsed_ms,
                res.output_path.display()
            );
            Ok(())
        }
        Commands::HeteroBatch {
            folder,
            out_dir,
            diversity,
            warmth,
            contrast,
            atmosphere,
            max_edge,
            limit,
            save_sidecar,
        } => {
            let res = run_hetero_batch_raws(
                &folder,
                &out_dir,
                TasteBias {
                    warmth,
                    contrast,
                    atmosphere,
                },
                diversity,
                max_edge,
                limit,
                save_sidecar,
            )?;
            println!(
                "千图千面异质化批修完成：{}/{} 成功（失败 {}）| 风格多样性 RMS={:.4} | 总耗时 {:.1} ms",
                res.succeeded, res.total, res.failed, res.style_spread_rms, res.total_ms
            );
            for it in &res.items {
                if let Some(e) = &it.error {
                    eprintln!("{}：{e}", it.raw_path.display());
                }
                println!(
                    "  {} | 意图={} | {:.1} ms → {:?}",
                    it.raw_path
                        .file_name()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_default(),
                    it.intent,
                    it.elapsed_ms,
                    it.output_path
                );
            }
            if res.failed > 0 {
                bail!(
                    "{} 张失败，其中 {} 张侧车保存失败",
                    res.failed,
                    res.sidecar_errors
                );
            }
            Ok(())
        }
        Commands::Compose {
            op,
            files,
            out,
            rows,
            cols,
            mode,
            title,
            watermark,
            strength,
            width,
            height,
            frames,
            max_edge,
        } => {
            let op_l = op.to_ascii_lowercase();
            if op_l == "parallax" {
                let res = compose_depth_parallax(&files[0], &out, frames, max_edge)?;
                println!(
                    "3D 景深微视差完成：{} 帧（空洞率 {:.2}%，{}×{}，{:.1} ms）→ {}",
                    res.frame_paths.len(),
                    res.unfilled_hole_ratio * 100.0,
                    res.width,
                    res.height,
                    res.elapsed_ms,
                    res.output_dir.display()
                );
                return Ok(());
            }
            let res = match op_l.as_str() {
                "grid" | "hstrip" | "vstrip" => compose_simple_grid(
                    &files,
                    &out,
                    mode.as_deref().unwrap_or(&op_l),
                    rows,
                    cols,
                    if op_l == "grid" { 16 } else { 0 },
                    if op_l == "grid" { 24 } else { 0 },
                    0.0,
                    true,
                    max_edge.or(Some(2048)),
                )?,
                "story" => compose_story_collage(
                    &files,
                    &out,
                    mode.as_deref().unwrap_or("polaroid"),
                    title.as_deref().unwrap_or("ALBA EDITION"),
                    watermark.as_deref(),
                    2200,
                    0.25,
                    max_edge.or(Some(2048)),
                )?,
                "double-exposure" | "double_exposure" => {
                    if files.len() < 2 {
                        bail!("double-exposure 需要 2 张照片");
                    }
                    compose_double_exposure(
                        &files[0],
                        &files[1],
                        &out,
                        mode.as_deref().unwrap_or("screen"),
                        strength.unwrap_or(0.85),
                        max_edge.or(Some(2048)),
                    )?
                }
                "freeform" => {
                    if files.len() < 2 {
                        bail!("freeform 至少需要 2 张照片");
                    }
                    compose_freeform_layers(
                        &files[0],
                        &files[1..],
                        &out,
                        strength.unwrap_or(0.45),
                        5,
                        max_edge.or(Some(2048)),
                    )?
                }
                "focus-stack" | "focus_stack" => {
                    compose_focus_stack(&files, &out, max_edge.or(Some(2048)))?
                }
                "star-trails" | "star_trails" | "nd1000" | "time-slice" | "time_slice"
                | "strobe" => compose_temporal_blend(
                    &files,
                    &out,
                    mode.as_deref().unwrap_or(&op_l.replace('-', "_")),
                    "left_to_right",
                    max_edge.or(Some(2048)),
                )?,
                "super-fusion" | "super_fusion" => {
                    if files.len() < 2 {
                        bail!("super-fusion 需要 高清原片 + 低清生成图");
                    }
                    compose_generative_super_fusion(
                        &files[0],
                        &files[1],
                        &out,
                        strength.unwrap_or(0.95),
                        0.25,
                        max_edge,
                    )?
                }
                "super-res" | "super_res" => {
                    compose_super_res(&files, &out, max_edge.or(Some(1280)))?
                }
                "retarget" => compose_retarget(
                    &files[0],
                    &out,
                    width.unwrap_or(1600),
                    height.unwrap_or(900),
                    max_edge.or(Some(1600)),
                )?,
                "best-moment" | "best_moment" => {
                    compose_best_moment(&files, &out, max_edge.or(Some(2048)))?
                }
                "material-transfer" | "material_transfer" => {
                    if files.len() < 2 {
                        bail!("material-transfer 需要主图 + 材质/眩光素材图");
                    }
                    compose_material_transfer(
                        &files[0],
                        &files[1],
                        &out,
                        mode.as_deref().unwrap_or("combined"),
                        strength.unwrap_or(0.75),
                        max_edge.or(Some(2048)),
                    )?
                }
                "multi-style" | "multi_style" => {
                    if files.len() < 2 {
                        bail!("multi-style 需要 1 张源图 + ≥1 张参考图");
                    }
                    compose_multi_ref_style(
                        &files[0],
                        &files[1..],
                        &[],
                        &out,
                        strength.unwrap_or(0.85),
                        max_edge.or(Some(2048)),
                    )?
                }
                other => bail!("未知 compose 操作：{other}"),
            };
            println!(
                "{} | 耗时 {:.1} ms → {}",
                res.summary,
                res.elapsed_ms,
                res.output_path.display()
            );
            Ok(())
        }
        Commands::FilmLab {
            file,
            out,
            preset,
            bokeh,
            bokeh_radius,
            flare,
            halation,
            max_edge,
            save_sidecar,
        } => {
            let cfg = OpticalLabConfig {
                film_enabled: true,
                film_preset: preset,
                halation_enabled: halation,
                bokeh_enabled: bokeh.is_some(),
                bokeh_kernel: bokeh.unwrap_or_else(|| "circular".into()),
                bokeh_max_radius_px: bokeh_radius,
                flare_enabled: flare.is_some(),
                flare_tint: flare.unwrap_or_else(|| "blue_cyan".into()),
                ..Default::default()
            };
            let base = alba_app::branch_from_head(&file, "cli_film")?;
            let res = run_optical_lab_file(&file, &base, &cfg, max_edge, Some(&out), save_sidecar)?;
            println!(
                "{} → {}",
                res.summary,
                res.output_path
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default()
            );
            Ok(())
        }
        Commands::ReverseGrade {
            reference,
            source,
            out_recipe,
        } => {
            let rep = reverse_grade_from_path(&reference, source.as_deref())?;
            println!(
                "逆向调色完成（paired={}，ΔE={:?}）：{}",
                rep.paired, rep.fit_delta_e, rep.summary
            );
            if let Some(p) = out_recipe {
                let written = write_text_no_clobber(&p, &rep.recipe.to_json()?)?;
                println!("白盒配方已落盘：{}", written.display());
            }
            Ok(())
        }
        Commands::SeriesMatch {
            files,
            reference_index,
            save_sidecars,
        } => {
            let rep = harmonize_series_files(&files, reference_index, save_sidecars)?;
            println!("{}", rep.summary);
            for item in &rep.items {
                println!(
                    "  {} | EV={:+.2} | Δmired={:+.1} | tint={:+.1} | contrast={:+.1}",
                    item.path.display(),
                    item.exposure_ev,
                    item.temperature_mired_delta,
                    item.tint_shift,
                    item.contrast_delta
                );
            }
            Ok(())
        }
        Commands::Curate { files, count } => {
            let story = curate_story_files(&files, count)?;
            println!(
                "自动策展完成：入选 {} 张，去重 {} 张",
                story.picks.len(),
                story.removed_duplicates.len()
            );
            for p in &story.picks {
                println!(
                    "  #{:02} [{:?}] {} (分={:.2}) — {}",
                    p.position + 1,
                    p.role,
                    p.id,
                    p.score,
                    p.reason
                );
            }
            Ok(())
        }
        Commands::SoftProof {
            file,
            target,
            out_warning,
            max_edge,
        } => {
            let recipe = alba_app::branch_from_head(&file, "cli_proof")?;
            let res = soft_proof_file(&file, &recipe, &target, max_edge)?;
            println!(
                "软打样 [{}] 完成（{}×{}，{:.1} ms）：超色域 {:.2}% ({} px)，最大 ΔE={:.2}，纸黑剪切 {:.2}%",
                res.target,
                res.width,
                res.height,
                res.elapsed_ms,
                res.out_of_gamut_ratio * 100.0,
                res.out_of_gamut_pixels,
                res.max_delta_e,
                res.black_clipped_ratio * 100.0
            );
            if let Some(p) = out_warning {
                let dst = alba_export::write_bytes_noclobber(&p, &res.warning_overlay_jpeg)?;
                println!("超色域警示图已保存：{}", dst.display());
            }
            Ok(())
        }
        Commands::UltraHdr {
            file,
            out,
            quality,
            max_edge,
        } => {
            let recipe = alba_app::branch_from_head(&file, "cli_uhdr")?;
            let (written, w, h, peak, ms) = export_ultra_hdr_raw(
                &file,
                &recipe,
                &out,
                &DevelopOptions::default(),
                quality,
                max_edge,
            )?;
            println!(
                "Ultra HDR Gain Map JPEG 导出完成：{} ({}×{}) | HDR 峰值={:.2}×SDR | {:.1} ms",
                written.display(),
                w,
                h,
                peak,
                ms
            );
            Ok(())
        }
        Commands::RunFlow {
            flow,
            file,
            out,
            max_edge,
            save_sidecar,
        } => {
            let wf = AlbaWorkflow::load_file(&flow)?;
            let res = run_workflow_on_file(&wf, &file, &out, max_edge, save_sidecar)?;
            for message in &res.diagnostics {
                eprintln!("{message}");
            }
            println!(
                "工作流「{}」完成：{} ({}×{}，{}，{:.1} ms)",
                res.workflow_name,
                res.output_path.display(),
                res.width,
                res.height,
                res.format,
                res.elapsed_ms
            );
            Ok(())
        }
        Commands::WatchFolder {
            input_dir,
            out_dir,
            flow,
            include_existing,
        } => {
            let wf = match flow {
                Some(p) => AlbaWorkflow::load_file(&p)?,
                None => AlbaWorkflow::default(),
            };
            let handle = start_watch_folder_darkroom(
                input_dir.clone(),
                out_dir.clone(),
                wf,
                500,
                !include_existing,
            )?;
            println!(
                "联机热文件夹暗房已启动：{} → {}（按 Ctrl+C 优雅停止）",
                input_dir.display(),
                out_dir.display()
            );
            let mut printed = 0;
            let mut tick = tokio::time::interval(std::time::Duration::from_millis(250));
            let stop = watch_shutdown();
            tokio::pin!(stop);
            loop {
                tokio::select! {
                    result=&mut stop=>{ result?; break; },
                    _=tick.tick()=>{let events=handle.events(); print_watch_events(&events[printed..]);printed=events.len();}
                }
            }
            let stats = handle.stats();
            let events = handle.stop();
            print_watch_events(&events[printed..]);
            let successes = events
                .iter()
                .filter(|e| e.kind == alba_app::WatchEventKind::Processed)
                .count();
            let failures = events
                .iter()
                .filter(|e| e.kind == alba_app::WatchEventKind::Failed)
                .count();
            println!(
                "联机热文件夹已安全退出，跳过已有 {}，成功 {}，失败 {}，停止前待处理 {}",
                stats.seen_existing_skipped, successes, failures, stats.pending
            );
            Ok(())
        }
    }
}

async fn watch_shutdown() -> std::io::Result<()> {
    #[cfg(windows)]
    {
        let mut brk = tokio::signal::windows::ctrl_break()?;
        tokio::select! { result=tokio::signal::ctrl_c()=>result, _=brk.recv()=>Ok(()) }
    }
    #[cfg(not(windows))]
    tokio::signal::ctrl_c().await
}

fn print_watch_events(events: &[alba_app::WatchEvent]) {
    for event in events {
        if let Some(path) = &event.path {
            println!("{}  {}", path.display(), event.detail);
        }
    }
}

fn cmd_probe(file: PathBuf) -> Result<()> {
    let decoder = FlashRawDecoder;
    let t0 = Instant::now();
    let info = decoder.probe(&file).context("探测 RAW 元数据失败")?;
    let preview = decoder.embedded_preview(&file)?;
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("文件：{}", file.display());
    println!("机型：{} {}", info.make, info.model);
    if let Some(lens) = &info.lens {
        println!("镜头：{lens}");
    }
    println!(
        "传感器：{}×{} ({} bit)，方向={}，黑电平={:?}，白电平={:?}，WarpRectilinear={}",
        info.width,
        info.height,
        info.bits_per_sample,
        info.orientation,
        info.black_level,
        info.white_level,
        info.has_warp_rectilinear
    );
    if let Some(p) = preview {
        println!(
            "内嵌预览：{}×{} ({} bytes)，耗时 {:.2} ms",
            p.width,
            p.height,
            p.jpeg.len(),
            ms
        );
    } else {
        println!("内嵌预览：无，探查耗时 {:.2} ms", ms);
    }
    Ok(())
}

fn cmd_cull(folder: PathBuf, recursive: bool, json_out: Option<PathBuf>) -> Result<()> {
    let summary = scan_and_cull_folder(&folder, recursive)?;
    println!(
        "选片完成：{} 张 RAW，总耗时 {:.1} ms（均张 {:.2} ms），连拍组 {} 个",
        summary.total_raws, summary.elapsed_ms, summary.avg_ms_per_photo, summary.burst_groups
    );
    for item in summary.items.iter().take(15) {
        println!(
            "  [{:<7}] {:<24} 分={:.2} 锐度={:>7.1} 高光溢出=[{:.1}%,{:.1}%,{:.1}%] 死黑=[{:.1}%,{:.1}%,{:.1}%]",
            item.pick,
            item.filename,
            item.score,
            item.sharpness_focus,
            item.clipped_highlights_pct[0],
            item.clipped_highlights_pct[1],
            item.clipped_highlights_pct[2],
            item.crushed_shadows_pct[0],
            item.crushed_shadows_pct[1],
            item.crushed_shadows_pct[2],
        );
    }
    if summary.items.len() > 15 {
        println!(
            "  … 其余 {} 张省略（加 --json 可导出全表）",
            summary.items.len() - 15
        );
    }
    if let Some(path) = json_out {
        let text = serde_json::to_string_pretty(&summary)?;
        let written = write_text_no_clobber(&path, &text)?;
        println!("已写出 JSON 选片报告：{}", written.display());
    }
    Ok(())
}

/// 原子无覆盖写出文本文件（同目录唯一临时文件 → `sync_all` → 遇重名自动编号，严禁截断或覆盖已有文件/原片）。
fn write_text_no_clobber(requested: &Path, text: &str) -> Result<PathBuf> {
    use std::io::Write as _;

    let dir = requested
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(dir)?;
    let stem = requested
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let ext = requested.extension().and_then(|s| s.to_str());

    let mut target = requested.to_path_buf();
    let mut seq = 1u32;
    while target.exists() {
        let candidate = match ext {
            Some(e) => format!("{stem}_{seq}.{e}"),
            None => format!("{stem}_{seq}"),
        };
        target = dir.join(candidate);
        seq += 1;
    }

    let tmp = dir.join(format!(".{stem}.{}.tmp", alba_catalog::new_id("out")));
    let res = (|| -> std::io::Result<()> {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(text.as_bytes())?;
        f.sync_all()?;
        drop(f);
        std::fs::hard_link(&tmp, &target)?;
        let _ = std::fs::remove_file(&tmp);
        Ok(())
    })();
    if let Err(e) = res {
        let _ = std::fs::remove_file(&tmp);
        return Err(e.into());
    }
    Ok(target)
}

fn cmd_develop(args: DevelopArgs) -> Result<()> {
    let mut recipe = if let Some(rp) = &args.recipe {
        alba_app::read_sidecar_head_recipe(rp)?
    } else {
        AlbaEditRecipe::new(
            AssetId::new(args.file.to_string_lossy().to_string()),
            alba_app::new_recipe_id("cli"),
        )
    };
    recipe.global.exposure_ev += args.exposure;
    recipe.global.contrast += args.contrast;
    recipe.global.highlights += args.highlights;
    recipe.global.shadows += args.shadows;
    recipe.global.whites += args.whites;
    recipe.global.blacks += args.blacks;
    recipe.global.vibrance += args.vibrance;
    recipe.global.saturation += args.saturation;
    recipe.global.clarity += args.clarity;
    recipe.global.texture += args.texture;
    recipe.global.dehaze += args.dehaze;
    recipe.detail.luminance_denoise += args.denoise_luma;
    recipe.detail.color_denoise += args.denoise_color;
    recipe.detail.sharpen_amount += args.sharpen;
    if args.sharpen > 0.0 {
        recipe.detail.sharpen_masking = args.sharpen_masking;
    }
    recipe.effects.vignette_amount += args.vignette;
    recipe.effects.grain_amount += args.grain;
    if args.straighten.abs() > 1e-4 {
        recipe.global.crop.angle_deg -= args.straighten;
    }
    if args.vertical_keystone.abs() > 1e-4 {
        recipe.perspective.vertical = args.vertical_keystone;
    }
    if args.horizontal_keystone.abs() > 1e-4 {
        recipe.perspective.horizontal = args.horizontal_keystone;
    }
    if args.auto_inscribe
        || args.straighten.abs() > 1e-4
        || args.vertical_keystone.abs() > 1e-4
        || args.horizontal_keystone.abs() > 1e-4
    {
        recipe.perspective.auto_inscribe = true;
    }
    if let Some(mapper) = args.tone_mapper.as_deref() {
        recipe.global.tone_mapper = match mapper {
            "sigmoid" => ToneMapper::Sigmoid,
            "filmic" => ToneMapper::Filmic,
            "neutral" => ToneMapper::Neutral,
            _ => ToneMapper::Agx,
        };
    }

    let output_domain = match args.color_space.to_ascii_lowercase().as_str() {
        "display-p3" | "display_p3" | "p3" => ColorDomain::DisplayP3,
        "adobe-rgb" | "adobe_rgb" | "adobergb" => ColorDomain::AdobeRgb,
        "prophoto" | "prophoto_rgb" | "prophoto-rgb" | "prophotorgb" => ColorDomain::ProPhotoRgb,
        "srgb" => ColorDomain::Srgb,
        s => bail!("未知目标色域 {s}"),
    };
    let mut fmt_name = args
        .out
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("jpg")
        .to_ascii_lowercase();
    if let Some(format) = args.format {
        fmt_name = format.to_ascii_lowercase();
    }
    if let Some(bits) = args.bit_depth {
        if fmt_name != "avif" {
            bail!("--bit-depth 只适用于 AVIF 导出");
        }
        fmt_name = format!("avif{bits}");
    }
    if let Some(path) = args.lut {
        recipe.luts = vec![alba_model::AdaptiveLutLayer {
            id: "cli_look".into(),
            source: path.to_string_lossy().into_owned(),
            enabled: true,
            strength: args.lut_strength.clamp(0., 1.),
            ..Default::default()
        }];
    }
    let dev_opts = DevelopOptions {
        max_long_edge: args.max_edge,
        prefer_gpu: !args.cpu,
        output_domain,
        ..DevelopOptions::default()
    };

    let (written, w, h, total_ms) = export_raw_pro(
        &args.file,
        &recipe,
        &args.out,
        &dev_opts,
        &fmt_name,
        args.quality,
        None,
    )?;
    if args.save_sidecar {
        if args.recipe.is_some() {
            let asset = alba_app::canonical_asset_id(&args.file)?;
            recipe.parent_recipe_id = (recipe.asset_id == asset).then_some(recipe.recipe_id);
            recipe.recipe_id = alba_app::new_recipe_id("cli");
        }
        let sc = write_sidecar_atomic(&args.file, &recipe)?;
        println!("侧车已落盘：{}", sc.display());
    }
    println!(
        "显影导出完成：{} ({}×{}) | 格式={} | 总计={:.1} ms",
        written.display(),
        w,
        h,
        fmt_name.to_uppercase(),
        total_ms
    );
    Ok(())
}

fn cmd_calibrate(file: PathBuf) -> Result<()> {
    let recipe = AlbaEditRecipe::new(
        AssetId::new(file.to_string_lossy().to_string()),
        RecipeId::new("calibrate"),
    );
    let table = calibrate_raw_sliders(&file, &recipe, &DevelopOptions::default())?;
    println!("{}", table.to_prompt_markdown());
    Ok(())
}

fn cmd_match_look(raw: PathBuf, reference: PathBuf, out: Option<PathBuf>) -> Result<()> {
    let (recipe, res) = match_look_raw_with_reference(&raw, &reference)?;
    println!(
        "Match Look 求解完成（{:.1} ms）：损失 {:.5} → 粗解 {:.5} → 精修 {:.5}",
        res.elapsed_ms, res.initial_loss, res.coarse_loss, res.refined_loss
    );
    println!(
        "相对白盒增量：EV={:+.2} 对比={:+.1} 高光={:+.1} 阴影={:+.1} 饱和={:+.1} 自然饱和={:+.1}",
        recipe.global.exposure_ev,
        recipe.global.contrast,
        recipe.global.highlights,
        recipe.global.shadows,
        recipe.global.saturation,
        recipe.global.vibrance
    );
    if let Some(p) = out {
        let written = write_text_no_clobber(&p, &recipe.to_json()?)?;
        println!("已保存配方：{}", written.display());
    }
    Ok(())
}

async fn cmd_ai_probe(gateway: Option<String>) -> Result<()> {
    let mut settings = LlmSettings::default();
    if let Some(url) = gateway
        && let Some(slot) = settings.slots.get_mut(0)
    {
        slot.source = alba_llm::ProviderSource::LocalGateway {
            gateway: alba_llm::GatewayKind::Magpie,
            base_url: Some(url),
        };
    }
    println!("=== 本地网关探测 ===");
    if let Some(slot) = settings.slot(&ModelSlotRole::DarkroomMaster) {
        match build_provider(&slot) {
            Ok(provider) => match provider.list_models().await {
                Ok(models) => {
                    println!(
                        "在线：{}，发现 {} 个模型（示例：{:?}）",
                        slot.source.base_url().unwrap_or_else(|| "default".into()),
                        models.len(),
                        models.iter().take(6).map(|m| &m.id).collect::<Vec<_>>()
                    );
                }
                Err(err) => println!("离线或探测失败：{err}"),
            },
            Err(err) => println!("构造驱动失败：{err}"),
        }
    }

    println!("\n=== 本机订阅执行器探测 ===");
    for probe in detect_executors(true).await {
        println!(
            "  {:<18} | 路径={:<48} | 版本={}",
            probe.kind.as_str(),
            probe
                .binary
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "未安装".into()),
            probe.version.unwrap_or_else(|| "-".into())
        );
    }
    Ok(())
}

fn parse_role(slot: &str) -> ModelSlotRole {
    match slot {
        "darkroom_master" => ModelSlotRole::DarkroomMaster,
        "batch_cull_tagger" => ModelSlotRole::BatchCullTagger,
        "aesthetic_reviewer" => ModelSlotRole::AestheticReviewer,
        _ => ModelSlotRole::FastCopilot,
    }
}

async fn cmd_ai_edit(
    file: PathBuf,
    prompt: String,
    slot_name: String,
    model_override: Option<String>,
    out: Option<PathBuf>,
    save_sidecar: bool,
) -> Result<()> {
    let settings = LlmSettings::default();
    let mut slot = settings
        .slot(&parse_role(&slot_name))
        .context("找不到对应角色插槽")?;
    if let Some(m) = model_override {
        slot.model_id = m;
    }
    let dev_opts = DevelopOptions {
        max_long_edge: Some(1536),
        prefer_gpu: true,
        ..DevelopOptions::default()
    };
    let report = run_ai_darkroom_edit(
        &file,
        &prompt,
        &slot,
        dev_opts,
        save_sidecar,
        None,
        CancellationToken::new(),
    )
    .await?;

    println!(
        "AI 暗房完成：模型={} | 步数={} | 工具调用={} | 耗时={} ms | 分支={}",
        report.model_id, report.steps, report.tool_calls, report.elapsed_ms, report.branch_count
    );
    println!("模型总结：\n{}", report.answer);

    if let Some(out_path) = out {
        let fmt = out_path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("jpg");
        let (written, _, _, _) = export_raw_pro(
            &file,
            &report.final_recipe,
            &out_path,
            &DevelopOptions::default(),
            fmt,
            92,
            None,
        )?;
        println!("已按 AI 最终配方全分辨率导出：{}", written.display());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn cmd_ai_batch(
    folder: PathBuf,
    prompt: String,
    checkpoint: PathBuf,
    log_dir: Option<PathBuf>,
    limit: Option<usize>,
    concurrency: usize,
    slot_name: String,
    model_override: Option<String>,
    save_sidecar: bool,
) -> Result<()> {
    let mut raws: Vec<PathBuf> = std::fs::read_dir(&folder)
        .with_context(|| format!("读取目录失败：{}", folder.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && is_raw_file(p))
        .collect();
    raws.sort();
    if let Some(n) = limit {
        raws.truncate(n);
    }
    if raws.is_empty() {
        bail!("目录 {} 中未找到 RAW 文件", folder.display());
    }

    let settings = LlmSettings::default();
    let mut slot = settings
        .slot(&parse_role(&slot_name))
        .context("找不到对应角色插槽")?;
    if let Some(m) = model_override {
        slot.model_id = m;
    }

    let report = run_ai_batch_folder(
        &format!(
            "alba-batch-{}",
            folder
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "run".into())
        ),
        raws,
        &prompt,
        &slot,
        &checkpoint,
        log_dir,
        concurrency,
        save_sidecar,
        CancellationToken::new(),
    )
    .await?;

    println!("{}", report.summary_text());
    Ok(())
}

fn cmd_bench(folder: PathBuf, develop_samples: usize, cpu: bool) -> Result<()> {
    println!("=== Alba 真机端到端评测（只读）：{} ===", folder.display());
    let cull = scan_and_cull_folder(&folder, false)?;
    println!(
        "[1/2 极速选片] {} 张 RAW，耗时 {:.1} ms（均张 {:.2} ms），连拍组 {} 个",
        cull.total_raws, cull.elapsed_ms, cull.avg_ms_per_photo, cull.burst_groups
    );

    let recipe = AlbaEditRecipe::new(AssetId::new("bench"), RecipeId::new("bench_v1"));
    let opts = DevelopOptions {
        max_long_edge: Some(2048),
        prefer_gpu: !cpu,
        ..DevelopOptions::default()
    };
    println!(
        "[2/2 真实显影抽样（最多 {} 张，2048px 代理）]",
        develop_samples
    );
    for item in cull.items.iter().take(develop_samples) {
        let dev = develop_raw_to_photo(&item.path, &recipe, &opts)?;
        println!(
            "  {:<22} {:<14} {}×{} | {} | DCP={:?} | 解码={:.1}ms 显影={:.1}ms | 高光溢出=[{:.2}%,{:.2}%,{:.2}%] 死黑=[{:.2}%,{:.2}%,{:.2}%]",
            item.filename,
            dev.raw_info.model,
            dev.image.width,
            dev.image.height,
            if dev.used_gpu { "GPU" } else { "CPU" },
            dev.dcp_profile_name,
            dev.decode_ms,
            dev.develop_ms,
            dev.clip_high_pct[0],
            dev.clip_high_pct[1],
            dev.clip_high_pct[2],
            dev.clip_low_pct[0],
            dev.clip_low_pct[1],
            dev.clip_low_pct[2],
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn cmd_sync_server(
    bind: String,
    data: PathBuf,
    pair: bool,
    proxy: bool,
    prefix: String,
    admin: Option<String>,
    ai_analyzer: bool,
    slot_name: String,
    model_override: Option<String>,
) -> Result<()> {
    use std::net::SocketAddr;
    use std::sync::Arc;

    use alba_app::LlmStyleAnalyzer;
    use alba_sync::{FileSyncStore, SyncServer, pairing::PairingStore};
    use tokio::net::TcpListener;

    let addr: SocketAddr = bind
        .parse()
        .with_context(|| format!("无效的监听地址：{bind}"))?;
    let listener = TcpListener::bind(addr).await?;
    let mut pairing = PairingStore::open(&data)?;
    if let Some(id) = admin {
        pairing.set_admin(&id, true)?;
    }
    if pair {
        pairing.set_enabled(true)?;
        println!("一次性配对码 {}，5 分钟有效", pairing.create_code()?.code);
    }
    let host_name = std::env::var("COMPUTERNAME")
        .or_else(|_| std::env::var("HOSTNAME"))
        .unwrap_or_else(|_| "Alba".into());
    let sync_store: Arc<dyn alba_sync::SyncStore> = Arc::new(FileSyncStore::open(&data)?);
    let mut server = SyncServer::new(host_name, pairing, Arc::clone(&sync_store));
    if ai_analyzer {
        let settings = LlmSettings::default();
        let mut slot = settings
            .slot(&parse_role(&slot_name))
            .context("找不到对应品味分析插槽")?;
        if let Some(m) = model_override {
            slot.model_id = m;
        }
        server = server.with_analyzer(Arc::new(
            LlmStyleAnalyzer::new(slot).with_store(Arc::clone(&sync_store)),
        ));
    }
    server = server.with_command_hook(Arc::new(AlbaStudioCommandExecutor::new(
        Arc::clone(&sync_store),
        data.join("remote_exports"),
    )));
    let behind_proxy = proxy || !prefix.trim().is_empty();
    if behind_proxy {
        server = server.behind_proxy(&prefix);
    }
    println!(
        "监听 {}，分享页 {}/share",
        listener.local_addr()?,
        prefix.trim_end_matches('/')
    );
    server
        .serve(listener, async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}

fn cmd_import_presets(library_dir: PathBuf, catalog_path: PathBuf) -> Result<()> {
    let mut cat = alba_catalog::Catalog::open(&catalog_path)?;
    let report = cat.import_preset_library(&library_dir)?;
    println!(
        "预设导入完成：{}/{} 条（XMP={}，CUBE={}，创意配方={}，标定对={}/{}），耗时 {} ms → {}",
        report.presets_ok,
        report.presets_total,
        report.xmp,
        report.cube,
        report.creative_recipes,
        report.pairs_resolved,
        report.pairs,
        report.elapsed_ms,
        catalog_path.display()
    );
    Ok(())
}

#[test]
fn develop_sidecar_preserves_head_and_mapper() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("test.png");
    let bytes = alba_export::encode(
        alba_export::RgbInput {
            width: 8,
            height: 8,
            encoding: alba_export::Encoding::Display,
            samples: alba_export::Samples::U16(&[18000; 192]),
        },
        &alba_export::ExportOptions {
            format: alba_export::ExportFormat::Png,
            ..Default::default()
        },
        &alba_export::BuiltinEncoder,
    )?;
    std::fs::write(&path, bytes)?;
    let mut r = AlbaEditRecipe::default();
    r.global.exposure_ev = 1.75;
    r.global.tone_mapper = ToneMapper::Sigmoid;
    let sc = write_sidecar_atomic(&path, &r)?;
    let output = tmp.path().join("out.png");
    let cli = Cli::try_parse_from([
        "alba",
        "develop",
        path.to_str().unwrap(),
        "-o",
        output.to_str().unwrap(),
        "--recipe",
        sc.to_str().unwrap(),
        "--save-sidecar",
        "--cpu",
    ])?;
    let Commands::Develop(args) = cli.command else {
        unreachable!()
    };
    cmd_develop(*args)?;
    let head = alba_app::read_sidecar_head_recipe(&sc)?;
    assert_eq!(head.global.exposure_ev, 1.75);
    assert_eq!(head.global.tone_mapper, ToneMapper::Sigmoid);
    assert_eq!(
        alba_app::read_sidecar_file(&path)?.unwrap().recipes.len(),
        2
    );
    Ok(())
}
