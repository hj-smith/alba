//! `alba-mcp`：stdio MCP 服务。外部 Claude Code / Codex / Antigravity / T3 Code / Pi 这样配：
//!
//! ```text
//! alba-mcp --catalog D:\Alba\catalog.db [--import-presets /path/to/preset-library]
//!          [--import-dir D:\照片\2026-12] [--thumbs D:\Alba\inspirations] [--no-sidecars]
//! ```
//! stdout 只走 MCP 协议，提示信息都写 stderr。

use std::path::{Path, PathBuf};
use std::sync::Arc;

use alba_app::{DevelopOptions, develop_raw_to_edited_linear, develop_raw_to_photo};
use alba_catalog::Catalog;
use alba_mcp::{AlbaMcpServer, CatalogSurface, FileImageRenderer, PreviewRenderer};
use alba_model::{AlbaEditRecipe, AlbaError, ImageF32, Result as AlbaResult};
use alba_review::RgbImage;
use anyhow::{Context, bail};
use rmcp::ServiceExt;

const SUPPORTED_EXTS: [&str; 18] = [
    "nef", "dng", "arw", "cr2", "cr3", "raf", "orf", "rw2", "pef", "srw", "iiq", "3fr", "jpg",
    "jpeg", "png", "tif", "tiff", "webp",
];

/// 全链路真引擎渲染器：RAW 文件直连 `alba-app`（flashraw + DCP + DX12/CPU 场景线性管线），
/// 普通位图与 RAW 共用后期与 Finish 链路。
#[derive(Default)]
struct AlbaEnginePreviewRenderer {
    bitmap_fallback: FileImageRenderer,
}

impl PreviewRenderer for AlbaEnginePreviewRenderer {
    fn render_display(
        &self,
        source: Option<&Path>,
        recipe: &AlbaEditRecipe,
        max_edge_px: Option<u32>,
    ) -> AlbaResult<RgbImage> {
        if let Some(path) = source {
            let opts = DevelopOptions {
                max_long_edge: max_edge_px,
                prefer_gpu: true,
                ..DevelopOptions::default()
            };
            let dev = develop_raw_to_photo(path, recipe, &opts)?;
            let rgb8 = dev.to_rgb8();
            return RgbImage::from_raw(dev.image.width, dev.image.height, rgb8)
                .ok_or_else(|| AlbaError::Render("显影 RGB8 缓冲尺寸与分辨率不一致".into()));
        }
        self.bitmap_fallback
            .render_display(source, recipe, max_edge_px)
    }

    fn render_linear(
        &self,
        source: Option<&Path>,
        recipe: &AlbaEditRecipe,
        max_edge_px: Option<u32>,
    ) -> AlbaResult<Option<ImageF32>> {
        if let Some(path) = source {
            let opts = DevelopOptions {
                max_long_edge: max_edge_px,
                prefer_gpu: true,
                ..DevelopOptions::default()
            };
            // 返回 Finish 前真正的场景线性 Rec.2020 工作底图，精准捕获 >1.0 高光溢出与负噪点
            return Ok(Some(develop_raw_to_edited_linear(path, recipe, &opts)?));
        }
        self.bitmap_fallback
            .render_linear(source, recipe, max_edge_px)
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let mut catalog_path = std::env::var_os("ALBA_CATALOG").map(PathBuf::from);
    let mut thumbs: Option<PathBuf> = None;
    let mut presets: Option<PathBuf> = None;
    let mut import_dirs: Vec<PathBuf> = Vec::new();
    let mut sidecars = true;
    let mut args = std::env::args_os().skip(1);
    while let Some(a) = args.next() {
        match a.to_string_lossy().as_ref() {
            "--catalog" => catalog_path = args.next().map(PathBuf::from),
            "--thumbs" => thumbs = args.next().map(PathBuf::from),
            "--import-presets" => presets = args.next().map(PathBuf::from),
            "--import-dir" => import_dirs.extend(args.next().map(PathBuf::from)),
            "--no-sidecars" => sidecars = false,
            "--version" => {
                println!("alba-mcp {}", env!("CARGO_PKG_VERSION"));
                return Ok(());
            }
            other => bail!(
                "不认识的参数：{other}（可用 --catalog --thumbs --import-presets --import-dir --no-sidecars）"
            ),
        }
    }
    let catalog_path = catalog_path.unwrap_or_else(|| PathBuf::from("alba-catalog.db"));
    let mut catalog = Catalog::open(&catalog_path)
        .with_context(|| format!("打开图库 {}", catalog_path.display()))?;
    catalog.write_sidecars = sidecars;
    if let Some(dir) = &presets {
        let r = catalog.import_preset_library(dir)?;
        eprintln!(
            "alba-mcp：预设导入 {}/{} 条，创意配方 {}，标定对 {}，{} ms",
            r.presets_ok, r.presets_total, r.creative_recipes, r.pairs, r.elapsed_ms
        );
    }
    // import_dir → import_file → apply_sidecar_file_as，统一用原片 BLAKE3 绑定资产与修订。
    for dir in &import_dirs {
        let n = alba_app::engine::import_catalog_dir(&mut catalog, dir, &SUPPORTED_EXTS)?.len();
        eprintln!("alba-mcp：登记 {} 张照片（{}）", n, dir.display());
    }
    let thumbs = thumbs.unwrap_or_else(|| {
        catalog_path
            .parent()
            .map(|p| p.join("inspiration-thumbs"))
            .unwrap_or_else(|| PathBuf::from("inspiration-thumbs"))
    });
    let surface = Arc::new(CatalogSurface::new(
        catalog,
        AlbaEnginePreviewRenderer::default(),
        thumbs,
    ));
    eprintln!(
        "alba-mcp {} 就绪：图库 {}",
        env!("CARGO_PKG_VERSION"),
        catalog_path.display()
    );
    let service = AlbaMcpServer::new(surface)
        .serve(rmcp::transport::stdio())
        .await?;
    service.waiting().await?;
    Ok(())
}
