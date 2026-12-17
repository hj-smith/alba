use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use alba_masterlab::{WatchConfig, WatchEventKind, WatchFolderEngine};

fn wait_until(limit: Duration, mut f: impl FnMut() -> bool) -> bool {
    let t = Instant::now();
    while t.elapsed() < limit {
        if f() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    f()
}

#[test]
fn stable_double_check_triggers_once_and_stops_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let seen: Arc<Mutex<BTreeMap<PathBuf, Vec<u64>>>> = Arc::default();
    let seen2 = Arc::clone(&seen);
    let engine = WatchFolderEngine::new(WatchConfig {
        dir: dir.path().to_path_buf(),
        poll_interval_ms: 25,
        stable_checks: 3,
        extensions: vec!["cr3".into(), "nef".into()],
        ..Default::default()
    });
    let handle = engine
        .start(move |job| {
            seen2
                .lock()
                .unwrap()
                .entry(job.path.clone())
                .or_default()
                .push(job.size_bytes);
            Ok(format!("显影 {} 字节", job.size_bytes))
        })
        .unwrap();
    assert!(handle.is_running());
    // 模拟相机分块写入 RAW：写的过程中不得触发
    let raw = dir.path().join("IMG_0001.CR3");
    let mut f = std::fs::File::create(&raw).unwrap();
    for _ in 0..20 {
        f.write_all(&[7u8; 4096]).unwrap();
        f.flush().unwrap();
        std::thread::sleep(Duration::from_millis(12));
        assert!(seen.lock().unwrap().is_empty(), "半写完的 RAW 被处理了");
    }
    drop(f);
    assert!(wait_until(Duration::from_secs(3), || handle
        .processed_count()
        == 1));
    // 第二张一次写完；临时文件和不在名单的扩展名不处理
    std::fs::write(dir.path().join("DSC_0002.nef"), vec![1u8; 10_000]).unwrap();
    std::fs::write(dir.path().join("DSC_0003.nef.part"), vec![1u8; 10]).unwrap();
    std::fs::write(dir.path().join("notes.txt"), b"x").unwrap();
    assert!(wait_until(Duration::from_secs(3), || handle
        .processed_count()
        == 2));
    std::thread::sleep(Duration::from_millis(300));
    {
        let s = seen.lock().unwrap();
        assert_eq!(s.len(), 2, "处理了 {:?}", s.keys().collect::<Vec<_>>());
        assert_eq!(s[&raw], vec![20 * 4096], "RAW 必须以完整大小只处理一次");
        assert_eq!(s[&dir.path().join("DSC_0002.nef")], vec![10_000]);
    }
    // 优雅停止：迅速返回、线程退出、回调闭包被释放
    let t = Instant::now();
    let events = handle.stop();
    assert!(
        t.elapsed() < Duration::from_millis(500),
        "停止耗时 {:?}",
        t.elapsed()
    );
    assert_eq!(Arc::strong_count(&seen), 1, "回调仍被后台线程持有");
    assert_eq!(events.first().unwrap().kind, WatchEventKind::Started);
    assert_eq!(events.last().unwrap().kind, WatchEventKind::Stopped);
    assert_eq!(
        events
            .iter()
            .filter(|e| e.kind == WatchEventKind::Processed)
            .count(),
        2
    );
}

#[test]
fn skips_existing_and_reprocesses_only_new_versions() {
    let dir = tempfile::tempdir().unwrap();
    let old = dir.path().join("old.arw");
    std::fs::write(&old, vec![0u8; 500]).unwrap();
    let count = Arc::new(Mutex::new(Vec::<(PathBuf, u64)>::new()));
    let c2 = Arc::clone(&count);
    let handle = WatchFolderEngine::new(WatchConfig {
        dir: dir.path().to_path_buf(),
        poll_interval_ms: 20,
        stable_checks: 2,
        ignore_existing: true,
        ..Default::default()
    })
    .start(move |job| {
        c2.lock().unwrap().push((job.path.clone(), job.size_bytes));
        if job.size_bytes == 13 {
            return Err(alba_model::AlbaError::Decode("坏文件".into()));
        }
        Ok("ok".into())
    })
    .unwrap();
    std::thread::sleep(Duration::from_millis(200));
    assert!(count.lock().unwrap().is_empty(), "启动前已有的文件不应处理");
    let bad = dir.path().join("bad.raf");
    std::fs::write(&bad, vec![0u8; 13]).unwrap();
    assert!(wait_until(Duration::from_secs(3), || count
        .lock()
        .unwrap()
        .len()
        == 1));
    // 同名覆盖成新内容 → 作为新版本再处理一次；内容不变则永不重复
    std::thread::sleep(Duration::from_millis(30));
    std::fs::write(&bad, vec![0u8; 99]).unwrap();
    assert!(wait_until(Duration::from_secs(3), || count
        .lock()
        .unwrap()
        .len()
        == 2));
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(count.lock().unwrap().len(), 2);
    let events = handle.stop();
    assert_eq!(
        events
            .iter()
            .filter(|e| e.kind == WatchEventKind::Failed)
            .count(),
        1
    );
    assert_eq!(Arc::strong_count(&count), 1);
}

#[test]
fn same_folder_output_never_loops_and_counts_are_separate() {
    let dir = tempfile::tempdir().unwrap();
    // 启动前已有 10 张，按设置跳过
    for i in 0..10 {
        std::fs::write(dir.path().join(format!("old_{i}.jpg")), vec![1u8; 100]).unwrap();
    }
    let engine = WatchFolderEngine::new(WatchConfig {
        dir: dir.path().to_path_buf(),
        poll_interval_ms: 20,
        stable_checks: 2,
        extensions: vec!["jpg".into(), "png".into()],
        ignore_existing: true,
        ..Default::default()
    })
    // 输出目录写成同一个文件夹（用不同写法：带 "." 的相对段）
    .with_output_dir(dir.path().join("."));
    let delivery = engine.delivery_dir().unwrap();
    assert!(delivery.ends_with(alba_masterlab::DELIVERY_SUBDIR));
    let calls = Arc::new(Mutex::new(Vec::<String>::new()));
    let (c2, deliv2, in_dir) = (
        Arc::clone(&calls),
        delivery.clone(),
        dir.path().to_path_buf(),
    );
    let handle = engine
        .start_with_outputs(move |job| {
            let name = job.path.file_name().unwrap().to_string_lossy().into_owned();
            c2.lock().unwrap().push(name.clone());
            if name.starts_with("bad") {
                return Err(alba_model::AlbaError::Decode("文件头损坏".into()));
            }
            let stem = job.path.file_stem().unwrap().to_string_lossy().into_owned();
            // 正确的成片写进 alba_delivered；另外故意在输入目录里也写一份带别的名字的副本，
            // 并通过 outputs 报告 —— 它也不能被再处理
            let out = deliv2.join(format!("{stem}_alba.jpg"));
            std::fs::write(&out, b"jpeg").unwrap();
            let side = in_dir.join(format!("{stem}-preview.png"));
            std::fs::write(&side, b"png").unwrap();
            Ok(alba_masterlab::WatchOutcome {
                message: format!("已出片 {}", out.display()),
                outputs: vec![out, side],
            })
        })
        .unwrap();
    assert!(handle.delivery_dir().is_some());
    std::fs::write(dir.path().join("photo.jpg"), vec![2u8; 300]).unwrap();
    std::fs::write(dir.path().join("bad.jpg"), vec![3u8; 300]).unwrap();
    // 旧版本留下的同目录成片也不能再当输入
    std::fs::write(dir.path().join("legacy_alba.jpg"), vec![4u8; 300]).unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        let s = handle.stats();
        s.succeeded == 1 && s.failed == 1
    }));
    std::thread::sleep(Duration::from_millis(300));
    let st = handle.stats();
    println!("{:?}", calls.lock().unwrap());
    for r in &st.recent_events {
        println!(
            "{:?} {} {:.1} ms {}",
            r.status, r.file_name, r.elapsed_ms, r.detail
        );
    }
    let mut names = calls.lock().unwrap().clone();
    names.sort();
    assert_eq!(names, ["bad.jpg", "photo.jpg"]);
    assert_eq!(st.seen_existing_skipped, 10);
    assert_eq!(st.succeeded, 1);
    assert_eq!(st.failed, 1);
    assert_eq!(st.pending, 0);
    assert_eq!(handle.processed_count(), 1, "界面只能显示成功 1 张");
    assert!(st.skipped_own_outputs >= 2);
    let bad = st
        .recent_events
        .iter()
        .find(|r| r.file_name == "bad.jpg")
        .unwrap();
    assert_eq!(bad.status, alba_masterlab::WatchItemStatus::Failed);
    assert!(bad.detail.contains("文件头损坏"));
    assert!(delivery.join("photo_alba.jpg").is_file());
    handle.stop();
}
