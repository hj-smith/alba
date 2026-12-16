//! 配方兼容快照：老文件能开、新版本写的未知内容原样写回。

use alba_model::{AlbaEditRecipe, AssetId, ColorDomain, FilterShape, RecipeId};
use serde_json::Value;

fn fixture(name: &str) -> String {
    let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// 老文件缺 schema_version 和大部分字段：照常打开，缺的取默认值。
#[test]
fn old_minimal_recipe_opens_with_defaults() {
    let recipe = AlbaEditRecipe::from_json(&fixture("recipe_old_minimal.alba.json")).unwrap();
    assert_eq!(recipe.schema_version, 1);
    assert_eq!(recipe.global.exposure_ev, 0.5);
    assert_eq!(recipe.filters[0].adjust.exposure_ev, -0.7);
    insta::assert_snapshot!(recipe.to_json().unwrap());
}

/// 新版本写的文件：顶层、嵌套结构里的未知字段，不认识的滤镜形状、LUT 来源、色彩域、作者，
/// 全部原样写回，一个字节的含义都不丢；更高的 schema_version 也原样保留。
#[test]
fn future_recipe_roundtrips_losslessly() {
    let text = fixture("recipe_future_v2.alba.json");
    let recipe = AlbaEditRecipe::from_json(&text).unwrap();
    assert_eq!(recipe.schema_version, 2);
    assert!(recipe.extra.contains_key("history_ops"));
    let FilterShape::Radial(radial) = &recipe.filters[0].shape else {
        panic!("第一个滤镜应识别为径向");
    };
    assert!(radial.extra.contains_key("falloff_curve"));
    assert!(matches!(recipe.filters[1].shape, FilterShape::Other(_)));
    assert_eq!(
        recipe.luts[0].input_domain,
        ColorDomain::Other("aces_ap1".into())
    );

    let written = recipe.to_json().unwrap();
    let before: Value = serde_json::from_str(&text).unwrap();
    let after: Value = serde_json::from_str(&written).unwrap();
    assert_eq!(before, after);

    // 再读再写一轮，文本完全一致
    assert_eq!(
        AlbaEditRecipe::from_json(&written)
            .unwrap()
            .to_json()
            .unwrap(),
        written
    );
    insta::assert_snapshot!(written);
}

/// 新建根版本的侧车格式（锁定字段名与默认值）。
#[test]
fn new_recipe_format() {
    let recipe = AlbaEditRecipe::new(AssetId::from_bytes(b"abc"), RecipeId::new("r-0001"));
    insta::assert_snapshot!(recipe.to_json().unwrap());
}
