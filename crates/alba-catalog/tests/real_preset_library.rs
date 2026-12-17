//! 真实只读导入本机存量预设库（通过环境变量 `ALBA_PRESET_LIBRARY_DIR` 指定）。未设置或目录不存在时跳过。

use std::path::PathBuf;

use alba_catalog::{Catalog, PresetFilter, TrashScope, new_id, preset_kind};
use alba_model::{AssetId, RevisionStore};

#[test]
fn import_real_937_presets() {
    let Ok(lib_str) = std::env::var("ALBA_PRESET_LIBRARY_DIR") else {
        eprintln!("未设置 ALBA_PRESET_LIBRARY_DIR，跳过真实预设库导入测试");
        return;
    };
    let dir = PathBuf::from(&lib_str);
    if !dir.join("presets.json").exists() {
        eprintln!("目录 {} 不含 presets.json，跳过真实导入", dir.display());
        return;
    }
    let src_before = std::fs::metadata(dir.join("presets.json"))
        .unwrap()
        .modified()
        .unwrap();
    let tmp = std::env::temp_dir().join(format!("alba_real_{}", new_id("t")));
    std::fs::create_dir_all(&tmp).unwrap();
    let mut cat = Catalog::open(&tmp.join("catalog.db")).unwrap();
    let report = cat.import_preset_library(&dir).unwrap();
    println!("{}", serde_json::to_string_pretty(&report).unwrap());

    assert_eq!(report.presets_total, 937);
    assert_eq!(report.presets_ok, 937, "失败：{:?}", report.failures);
    assert!(report.failures.is_empty());
    assert_eq!(report.xmp + report.cube, 937);
    assert_eq!(report.creative_recipes, 6);
    assert_eq!(report.pairs, 30);
    assert_eq!(report.pairs_resolved, 30);

    // 库里条数与来源一致；可检索；可套用到照片
    let all = cat
        .presets(&PresetFilter {
            include_duplicates: true,
            scope: TrashScope::All,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(all.len(), 937 + 6);
    let hdr = cat
        .presets(&PresetFilter {
            query: Some("HDR".into()),
            kind: Some(preset_kind::XMP.into()),
            limit: Some(5),
            ..Default::default()
        })
        .unwrap();
    assert!(!hdr.is_empty());
    let recipe = cat
        .apply_preset(&hdr[0].preset_id, &AssetId::new("demo"), None, true)
        .unwrap();
    assert_eq!(cat.load(&recipe.recipe_id).unwrap(), recipe);

    // 重复导入：全部按编号更新，不新增
    let again = cat.import_preset_library(&dir).unwrap();
    assert_eq!(again.presets_new, 0);
    assert_eq!(again.presets_updated, 937);

    // 来源文件一个字节没动
    assert_eq!(
        std::fs::metadata(dir.join("presets.json"))
            .unwrap()
            .modified()
            .unwrap(),
        src_before
    );
    drop(cat);
    std::fs::remove_dir_all(&tmp).unwrap();
}
