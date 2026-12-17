//! 真实导入存量预设库并打印统计：
//! `cargo run --release -p alba-catalog --example import_presets -- <库目录> <图库.db>`

use std::path::PathBuf;

use alba_catalog::{Catalog, PresetFilter, TrashScope};

fn main() -> alba_model::Result<()> {
    let mut args = std::env::args().skip(1);
    let lib = PathBuf::from(
        args.next()
            .or_else(|| std::env::var("ALBA_PRESET_LIBRARY_DIR").ok())
            .expect("请传入预设库目录路径或设置 ALBA_PRESET_LIBRARY_DIR"),
    );
    let db = PathBuf::from(args.next().unwrap_or_else(|| "alba_presets_demo.db".into()));
    let started = std::time::Instant::now();
    let mut cat = Catalog::open(&db)?;
    let report = cat.import_preset_library(&lib)?;
    let total_ms = started.elapsed().as_millis();
    println!("{}", serde_json::to_string_pretty(&report)?);
    println!("journal_mode = {}", cat.journal_mode()?);
    println!("按种类：{:?}", cat.preset_counts()?);
    let live = cat.presets(&PresetFilter {
        include_duplicates: true,
        scope: TrashScope::Live,
        ..Default::default()
    })?;
    let dedup = cat.presets(&PresetFilter {
        scope: TrashScope::Live,
        ..Default::default()
    })?;
    println!(
        "在用预设 {} 条（去参数重复后 {} 条）；标定对 {} 对",
        live.len(),
        dedup.len(),
        cat.preset_pairs()?.len()
    );
    println!(
        "成功率 {:.1}%（{}/{}）；导入耗时 {} ms；含打开图库总耗时 {} ms",
        100.0 * report.presets_ok as f64 / report.presets_total.max(1) as f64,
        report.presets_ok,
        report.presets_total,
        report.elapsed_ms,
        total_ms
    );
    Ok(())
}
