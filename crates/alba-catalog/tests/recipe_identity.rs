//! 配方主键跨照片不串片；复制来的异片侧车原样隔离。

use std::path::PathBuf;

use alba_catalog::{Catalog, new_id, sidecar_path_for};
use alba_model::{AlbaEditRecipe, RecipeId, RevisionStore};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("alba_{tag}_{}", new_id("t")));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn same_recipe_id_never_moves_to_another_asset() {
    let root = temp_dir("rid");
    let (a_path, b_path) = (root.join("A.NEF"), root.join("B.NEF"));
    std::fs::write(&a_path, vec![1u8; 5000]).unwrap();
    std::fs::write(&b_path, vec![2u8; 6000]).unwrap();
    let mut cat = Catalog::open(&root.join("c.db")).unwrap();
    let a = cat.import_file(&a_path).unwrap().asset_id;
    let b = cat.import_file(&b_path).unwrap().asset_id;
    let mut ra = AlbaEditRecipe::new(a.clone(), RecipeId::new("look-1"));
    ra.global.exposure_ev = 0.7;
    cat.save(&ra).unwrap();
    // 另一张照片想用同一配方编号：拒绝，原配方原封不动
    let mut rb = AlbaEditRecipe::new(b.clone(), RecipeId::new("look-1"));
    rb.global.exposure_ev = -2.0;
    let err = cat.save(&rb).unwrap_err().to_string();
    assert!(err.contains("已属于照片"), "{err}");
    let back = cat.load(&RecipeId::new("look-1")).unwrap();
    assert_eq!(back.asset_id, a);
    assert_eq!(back.global.exposure_ev, 0.7);
    assert!(cat.revisions(&b).unwrap().is_empty());

    // 把 A 的侧车复制给 B（常见的“粘贴调色”误操作）后重新导入 B
    std::fs::copy(sidecar_path_for(&a_path), sidecar_path_for(&b_path)).unwrap();
    let b2 = cat.import_file(&b_path).unwrap();
    assert_eq!(b2.asset_id, b, "B 仍按自己的内容散列认身份");
    let a_revs = cat.revisions(&a).unwrap();
    assert_eq!(a_revs.len(), 1);
    assert_eq!(a_revs[0].global.exposure_ev, 0.7);
    let b_revs = cat.revisions(&b).unwrap();
    assert!(b_revs.is_empty());
    assert_eq!(cat.head(&b).unwrap(), None);
    let orphan = b_path.with_extension(format!("NEF.alba.orphaned.{}.json", &a.as_str()[..8]));
    assert_eq!(
        std::fs::read(orphan).unwrap(),
        std::fs::read(sidecar_path_for(&a_path)).unwrap()
    );
    // 另一张原片必须通过显式新建版本获得自己的配方。
    rb.recipe_id = RecipeId::new("look-2");
    cat.save(&rb).unwrap();
    assert_eq!(cat.load(&rb.recipe_id).unwrap().global.exposure_ev, -2.0);
    drop(cat);
    std::fs::remove_file(root.join("c.db")).unwrap();
    let _ = std::fs::remove_file(root.join("c.db-wal"));
    let _ = std::fs::remove_file(root.join("c.db-shm"));
    let mut cat = Catalog::open(&root.join("c.db")).unwrap();
    let rep = cat.rebuild_from_sidecars(&root).unwrap();
    assert!(rep.failures.is_empty(), "{:?}", rep.failures);
    assert_eq!(cat.revisions(&a).unwrap().len(), 1);
    assert_eq!(cat.revisions(&b).unwrap().len(), 1);
    assert_eq!(cat.load(&RecipeId::new("look-1")).unwrap().asset_id, a);
    let _ = std::fs::remove_dir_all(&root);
}
