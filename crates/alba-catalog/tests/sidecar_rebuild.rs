//! 侧车原子写 + 数据库整个删掉后从侧车 100% 重建配方树。

use std::path::{Path, PathBuf};

use alba_catalog::{Catalog, SIDECAR_SUFFIX, TrashScope, new_id, sidecar_path_for};
use alba_model::{AssetId, RevisionStore};
use serde_json::json;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("alba_{tag}_{}", new_id("t")));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn snapshot(cat: &Catalog, ids: &[AssetId]) -> serde_json::Value {
    let mut out = Vec::new();
    for id in ids {
        let a = cat.asset(id).unwrap();
        out.push(json!({
            "asset": id,
            "head": cat.head(id).unwrap(),
            "rating": a.rating, "flag": a.flag, "color": a.color_label,
            "extra": a.extra,
            "tree": cat.revision_tree(id).unwrap().iter()
                .map(|n| json!([n.recipe_id, n.parent_recipe_id, n.label, n.created_at_ms, n.deleted_at_ms, n.is_head]))
                .collect::<Vec<_>>(),
            "recipes": cat.all_revisions_including_trash(id).unwrap(),
        }));
    }
    serde_json::Value::Array(out)
}

fn file_hash(p: &Path) -> String {
    blake3::hash(&std::fs::read(p).unwrap())
        .to_hex()
        .to_string()
}

#[test]
fn wipe_database_then_rebuild_from_sidecars_is_lossless() {
    let root = temp_dir("rebuild");
    let shots = root.join("照片").join("示例外拍组");
    std::fs::create_dir_all(&shots).unwrap();
    let mut raws = Vec::new();
    for i in 0..5u8 {
        let p = shots.join(format!("DSC_{i:04}.NEF"));
        std::fs::write(&p, vec![i; 4096 + i as usize]).unwrap();
        raws.push(p);
    }
    let raw_hashes: Vec<String> = raws.iter().map(|p| file_hash(p)).collect();
    let db = root.join("catalog.db");

    let (ids, before) = {
        let mut cat = Catalog::open(&db).unwrap();
        assert_eq!(cat.journal_mode().unwrap(), "wal");
        let assets = cat.import_dir(&shots, &["nef"]).unwrap();
        assert_eq!(assets.len(), 5);
        let ids: Vec<AssetId> = assets.iter().map(|a| a.asset_id.clone()).collect();
        for (i, id) in ids.iter().enumerate() {
            let root = cat.create_root_recipe(id, "原始").unwrap();
            let warm = cat
                .branch_recipe(
                    &root.recipe_id,
                    Some("暖调"),
                    Some(&json!({"global": {"temperature_k": 6200.0, "exposure_ev": 0.3}})),
                    true,
                )
                .unwrap();
            let cool = cat
                .branch_recipe(
                    &root.recipe_id,
                    Some("暖调"),
                    Some(&json!({"global": {"temperature_k": 4800.0}, "未来扩展": {"k": i}})),
                    false,
                )
                .unwrap();
            cat.branch_recipe(
                &warm.recipe_id,
                Some("暖调-压高光"),
                Some(&json!({"global": {"highlights": -40.0}})),
                false,
            )
            .unwrap();
            if i % 2 == 0 {
                cat.trash(&cool.recipe_id).unwrap();
            }
            cat.set_asset_marks(
                id,
                Some(i as i32),
                Some(if i == 3 { -1 } else { 1 }),
                Some("red"),
            )
            .unwrap();
        }
        (ids.clone(), snapshot(&cat, &ids))
    };

    // 侧车都在，无残留临时文件；原片字节一个没动
    let names: Vec<String> = std::fs::read_dir(&shots)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        names.iter().filter(|n| n.ends_with(SIDECAR_SUFFIX)).count(),
        5
    );
    assert!(names.iter().all(|n| !n.ends_with(".tmp")), "{names:?}");
    for (p, h) in raws.iter().zip(&raw_hashes) {
        assert_eq!(&file_hash(p), h, "原片必须只读");
        assert!(sidecar_path_for(p).exists());
    }

    // 侧车里塞一个外部工具写的未知字段，重建后要原样保留
    let sc = sidecar_path_for(&raws[0]);
    let mut v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&sc).unwrap()).unwrap();
    v["外部工具"] = json!({"lightroom_uuid": "4E86"});
    std::fs::write(&sc, serde_json::to_string_pretty(&v).unwrap()).unwrap();

    // 把数据库连同 WAL 整个删掉
    for suffix in ["", "-wal", "-shm"] {
        let p = PathBuf::from(format!("{}{suffix}", db.display()));
        if p.exists() {
            std::fs::remove_file(p).unwrap();
        }
    }
    assert!(!db.exists());

    let mut cat = Catalog::open(&db).unwrap();
    assert!(cat.assets(&Default::default()).unwrap().is_empty());
    let report = cat.rebuild_from_sidecars(&root).unwrap();
    assert_eq!(report.sidecars_found, 5);
    assert_eq!(report.assets, 5);
    assert_eq!(report.recipes, 20);
    assert_eq!(report.trashed_recipes, 3);
    assert!(report.failures.is_empty(), "{:?}", report.failures);

    let mut after = snapshot(&cat, &ids);
    // 唯一预期差别：第 0 张多了外部工具写进侧车的未知字段
    assert_eq!(
        after[0]["extra"]["外部工具"],
        json!({"lightroom_uuid": "4E86"})
    );
    after[0]["extra"]
        .as_object_mut()
        .unwrap()
        .remove("外部工具");
    assert_eq!(
        after, before,
        "配方树、当前版本、回收站、星级旗标逐字节一致"
    );
    assert_eq!(cat.assets(&Default::default()).unwrap().len(), 5);
    assert_eq!(
        cat.assets(&alba_catalog::AssetFilter {
            flag: Some(-1),
            scope: TrashScope::Live,
            ..Default::default()
        })
        .unwrap()
        .len(),
        1
    );

    // 重建后再改一笔，未知字段随侧车写回
    cat.set_asset_marks(&ids[0], Some(5), None, None).unwrap();
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&sc).unwrap()).unwrap();
    assert_eq!(v["外部工具"], json!({"lightroom_uuid": "4E86"}));
    assert_eq!(v["rating"], json!(5));

    drop(cat);
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn albums_allow_duplicates_rename_trash_restore() {
    let mut cat = Catalog::open_in_memory().unwrap();
    let a = cat.create_album("示例相册 A", "").unwrap();
    let b = cat.create_album("示例相册 A", "第二个同名相册").unwrap();
    assert_ne!(a.album_id, b.album_id);
    let ids = [AssetId::new("x1"), AssetId::new("x2")];
    for id in &ids {
        cat.create_root_recipe(id, "").unwrap();
    }
    cat.add_to_album(&a.album_id, &ids).unwrap();
    cat.add_to_album(&a.album_id, &ids).unwrap();
    assert_eq!(cat.album(&a.album_id).unwrap().item_count, 2);
    let renamed = cat
        .update_album(&a.album_id, Some("示例相册精选"), None, None)
        .unwrap();
    assert_eq!(renamed.name, "示例相册精选");
    cat.trash_album(&b.album_id).unwrap();
    assert_eq!(cat.albums(TrashScope::Live).unwrap().len(), 1);
    assert_eq!(cat.albums(TrashScope::Trashed).unwrap().len(), 1);
    cat.restore_album(&b.album_id).unwrap();
    assert_eq!(cat.albums(TrashScope::Live).unwrap().len(), 2);
    let in_album = cat
        .assets(&alba_catalog::AssetFilter {
            album_id: Some(a.album_id.clone()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(in_album.len(), 2);
}
