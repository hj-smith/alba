use alba_sync::{
    FileSyncStore, StyleAnalyzerHook, SyncServer, SyncStore,
    pairing::PairingStore,
    store::{Filter, GalleryEntry, Inspiration, StyleCard},
};
use async_trait::async_trait;
use base64::{
    Engine,
    engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD},
};
use image::{ImageFormat, Rgb, RgbImage};
use reqwest::{
    Client, RequestBuilder,
    multipart::{Form, Part},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, io::Cursor, net::SocketAddr, sync::Arc, time::Duration};
use tokio::{
    net::{TcpListener, TcpStream},
    sync::{Notify, oneshot},
    task::JoinHandle,
};

struct Running {
    client: Client,
    base: String,
    addr: SocketAddr,
    stop: oneshot::Sender<()>,
    task: JoinHandle<alba_model::Result<()>>,
}
impl Running {
    async fn start(server: SyncServer) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (stop, rx) = oneshot::channel();
        let task = tokio::spawn(server.serve(listener, async {
            let _ = rx.await;
        }));
        Self {
            base: format!("http://{addr}"),
            client: Client::builder()
                .no_proxy()
                .timeout(Duration::from_secs(45))
                .build()
                .unwrap(),
            addr,
            stop,
            task,
        }
    }
    fn get(&self, path: &str) -> RequestBuilder {
        self.client.get(format!("{}{path}", self.base))
    }
    fn post(&self, path: &str) -> RequestBuilder {
        self.client.post(format!("{}{path}", self.base))
    }
    async fn close(self) {
        self.stop.send(()).unwrap();
        self.task.await.unwrap().unwrap();
        assert!(TcpStream::connect(self.addr).await.is_err());
        println!("TCP {} closed", self.addr);
    }
}
async fn status(r: RequestBuilder, expected: u16) {
    let response = r.send().await.unwrap();
    assert_eq!(
        response.status(),
        expected,
        "{}",
        response.text().await.unwrap()
    );
}
async fn call(r: RequestBuilder) -> Value {
    let res = r.send().await.unwrap();
    let status = res.status();
    let body = res.text().await.unwrap();
    assert!(status.is_success(), "{status} {body}");
    serde_json::from_str(&body).unwrap()
}
fn photo(seed: u8, format: ImageFormat) -> Vec<u8> {
    let mut bytes = Cursor::new(Vec::new());
    RgbImage::from_fn(640, 320, |x, y| Rgb([x as u8, y as u8, seed]))
        .write_to(&mut bytes, format)
        .unwrap();
    bytes.into_inner()
}
fn jpeg() -> Vec<u8> {
    if let Ok(file) = std::env::var("ALBA_TEST_JPEG") {
        return fs::read(file).unwrap();
    }
    photo(200, ImageFormat::Jpeg)
}
struct TestHook(Notify);
#[async_trait]
impl StyleAnalyzerHook for TestHook {
    async fn analyze(&self, item: &Inspiration, original: &[u8]) -> alba_model::Result<StyleCard> {
        assert_eq!(format!("{:x}", Sha256::digest(original)), item.sha256);
        self.0.notified().await;
        Ok(StyleCard {
            analyzer: "test".into(),
            summary: "深度卡片".into(),
            memory_rules: vec!["保留冷调".into()],
            ..Default::default()
        })
    }
}

#[tokio::test]
async fn phone_to_desktop() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let db = Arc::new(FileSyncStore::open(root).unwrap());
    db.publish(GalleryEntry {
        id: "out".into(),
        filename: "成片.jpg".into(),
        ..Default::default()
    })
    .unwrap();
    let hook = Arc::new(TestHook(Notify::new()));
    let app = Running::start(
        SyncServer::new("暗房", PairingStore::open(root).unwrap(), db.clone())
            .with_analyzer(hook.clone()),
    )
    .await;
    let get = |p: &str| app.get(&format!("/api/{p}"));
    let post = |p: &str| app.post(&format!("/api/{p}"));
    let health = call(get("health")).await;
    assert_eq!(
        health,
        json!({"ok":true,"app":"alba","version":env!("CARGO_PKG_VERSION"),"serverName":"暗房","protocolVersion":"0.1"})
    );
    status(get("jobs"), 401).await;
    status(post("device-pair/code"), 403).await;
    status(
        get("device-pair/state").header("X-Forwarded-For", "127.0.0.1"),
        401,
    )
    .await;
    status(
        post("device-pair/code").header("origin", "https://invalid.example"),
        401,
    )
    .await;
    let enable = |enabled: bool| post("device-pair/state").json(&json!({"enabled":enabled}));
    call(enable(true)).await;
    let first = call(post("device-pair/code")).await;
    let exchange = |code: &str| {
        post("device-pair/exchange")
            .json(&json!({"code":code,"deviceName":"相机","platform":"ios"}))
    };
    for _ in 0..10 {
        status(exchange("bad"), 401).await;
    }
    status(exchange(first["code"].as_str().unwrap()), 429).await;
    call(enable(false)).await;
    call(enable(true)).await;
    let next = call(post("device-pair/code")).await;
    let code = next["code"].as_str().unwrap();
    assert_eq!(code.len(), 6);
    assert!(code.bytes().all(|b| b.is_ascii_digit()));
    let (a, b) = tokio::join!(exchange(code).send(), exchange(code).send());
    let mut replies = [a.unwrap(), b.unwrap()];
    replies.sort_by_key(|r| r.status());
    let [accepted, rejected] = replies;
    assert_eq!(accepted.status(), 200);
    assert_eq!(rejected.status(), 401);
    let grant: Value = accepted.json().await.unwrap();
    status(exchange(code), 401).await;
    let token = grant["token"].as_str().unwrap();
    assert_eq!(URL_SAFE_NO_PAD.decode(token).unwrap().len(), 32);
    let read = |p: &str| get(p).bearer_auth(token);
    let write = |p: &str| post(p).bearer_auth(token);
    status(write("device-pair/code"), 403).await;
    let ping = call(read("device-pair/ping")).await;
    assert_eq!(ping["deviceId"], grant["deviceId"]);
    assert_eq!(ping["deviceName"], "相机");
    let public = call(get("device-pair/state")).await;
    assert!(public["devices"][0]["lastUsedAt"].is_string());
    let hash = format!("{:x}", Sha256::digest(token));
    let disk = fs::read_to_string(root.join("device-tokens.json")).unwrap();
    assert!(disk.contains(&hash) && !disk.contains(token));
    assert!(!public.to_string().contains(&hash) && !public.to_string().contains(token));
    let img = jpeg();
    let path = "inspirations/ingest";
    let result = call(
        write(path).multipart(
            Form::new()
                .part("image", Part::bytes(img.clone()).file_name("相片.jpg"))
                .text("scene_bucket", "雪山日出")
                .text("note", "初稿")
                .text("sentiment", "love")
                .text("source_app", "相册")
                .text("source_url", "https://example.org/a")
                .text("tags", "[\"山\",\"山\"]")
                .text("trigger_llm_analysis", "true"),
        ),
    )
    .await;
    assert_eq!(result["sha256"], format!("{:x}", Sha256::digest(&img)));
    assert_eq!(result["deduplicated"], false);
    assert_eq!(result["llm_analysis_queued"], true);
    assert_eq!(result["style_card"]["analyzer"], "oklab");
    assert_eq!(result["tags"], json!(["山", "山"]));
    assert_eq!(result["source_app"], "相册");
    assert_eq!(result["sentiment"], "love");
    let id = result["id"].as_str().unwrap();
    assert_eq!(fs::read(root.join("originals").join(id)).unwrap(), img);
    let palette = result["palette_hex"].as_array().unwrap();
    assert_eq!(palette.len(), 5);
    assert!(
        palette
            .iter()
            .all(|c| c.as_str().unwrap().starts_with('#') && c.as_str().unwrap().len() == 7)
    );
    let stats = &result["oklab_summary"];
    let light = stats["lightness_percentiles"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_f64().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(light.len(), 5);
    assert!(light.is_sorted());
    assert!((light[4] - light[0] - stats["contrast"].as_f64().unwrap()).abs() < 1e-9);
    let item = format!("inspirations/{id}");
    let thumb = read(&format!("{item}/thumb")).send().await.unwrap();
    assert_eq!(thumb.headers()["content-type"], "image/webp");
    let decoded =
        image::load_from_memory_with_format(&thumb.bytes().await.unwrap(), ImageFormat::WebP)
            .unwrap();
    assert_eq!(decoded.width().max(decoded.height()), 512);
    assert_eq!(
        ["shadows", "midtones", "highlights"]
            .map(|z| stats[z]["count"].as_u64().unwrap())
            .iter()
            .sum::<u64>(),
        u64::from(decoded.width() * decoded.height())
    );
    println!(
        "JPEG {} bytes, SHA256 {id}, WebP {}x{}, palette {}, L {:?}, warmth {}, contrast {}",
        img.len(),
        decoded.width(),
        decoded.height(),
        result["palette_hex"],
        light,
        stats["warmth"],
        stats["contrast"]
    );
    let second = call(
        write(path)
            .json(&json!({"image":STANDARD.encode(&img),"note":"再分享","tags":["光","光"]})),
    )
    .await;
    assert_eq!(second["id"], id);
    assert_eq!(second["deduplicated"], true);
    assert_eq!(second["note"], "再分享");
    assert_eq!(second["tags"], json!(["光", "光"]));
    assert_eq!(second["scene_bucket"], "雪山日出");
    assert_eq!(second["sentiment"], "love");
    assert_eq!(fs::read_dir(root.join("originals")).unwrap().count(), 1);
    assert_eq!(fs::read_dir(root.join("thumbs")).unwrap().count(), 1);
    hook.0.notify_one();
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if call(read("jobs")).await["jobs"][0]["status"] == "done" {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    let url = format!("{}/api/{item}", app.base);
    let edited = call(app.client.patch(&url).bearer_auth(token).json(
        &json!({"note":"蓝调","tags":["海","海"],"scene_bucket":"night","sentiment":"like"}),
    ))
    .await;
    assert_eq!(edited["style_card"]["memory_rules"][0], "保留冷调");
    assert_eq!(edited["sentiment"], "like");
    assert_eq!(edited["tags"], json!(["海", "海"]));
    assert_eq!(
        call(read("inspirations?scene=night&q=蓝调")).await[0]["id"],
        id
    );
    call(app.client.delete(&url).bearer_auth(token)).await;
    assert_eq!(call(read("inspirations")).await, json!([]));
    assert_eq!(call(read("inspirations?scope=trashed")).await[0]["id"], id);
    assert_eq!(call(read("inspirations?scope=all")).await[0]["id"], id);
    call(write(&format!("{item}/restore"))).await;
    let form = Form::new()
        .part("image", Part::bytes(photo(30, ImageFormat::Png)))
        .part("image", Part::bytes(photo(60, ImageFormat::WebP)))
        .part("image", Part::bytes(photo(90, ImageFormat::Png)));
    assert_eq!(
        call(write(path).multipart(form)).await["items"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
    for n in [2, 4] {
        let group = call(read(&format!("taste/duel?count={n}"))).await;
        let ids = group["candidates"].as_array().unwrap();
        assert_eq!(ids.len(), n);
        let vote =
            call(write("taste/vote").json(&json!({"chosen":ids[0],"rejected":&ids[1..]}))).await;
        assert_eq!(vote["device_id"], grant["deviceId"]);
    }
    assert_eq!(
        call(read("gallery/recent")).await[0]["filename"],
        "成片.jpg"
    );
    call(post("device-pair/revoke").json(&json!({"deviceId":grant["deviceId"]}))).await;
    status(read("device-pair/ping"), 401).await;
    status(read("inspirations"), 401).await;
    let page = app.get("/share").send().await.unwrap();
    assert_eq!(page.status(), 200);
    assert!(!page.headers().contains_key("set-cookie"));
    let html = page.text().await.unwrap();
    assert!(
        html.contains("<!doctype html>")
            && html.contains("multiple")
            && html.contains("paste")
            && html.contains("credentials:'omit'")
    );
    app.close().await;
    let reopened = FileSyncStore::open(root).unwrap();
    assert_eq!(reopened.votes().len(), 2);
    assert_eq!(reopened.list(Filter::default()).unwrap().len(), 4);
    assert!(PairingStore::open(root).unwrap().verify(token).is_none());
}

#[tokio::test]
async fn nas_prefix_and_deferred_analysis() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let mut pair = PairingStore::open(root).unwrap();
    pair.set_enabled(true).unwrap();
    let code = pair.create_code().unwrap();
    let g = pair.exchange(&code.code, "电脑", "desktop").unwrap();
    pair.set_admin(&g.device_id, true).unwrap();
    let app = Running::start(
        SyncServer::new("NAS", pair, Arc::new(FileSyncStore::open(root).unwrap()))
            .behind_proxy("/nas/alba/"),
    )
    .await;
    status(app.get("/nas/alba/share/"), 200).await;
    status(app.post("/nas/alba/api/device-pair/code"), 401).await;
    status(
        app.post("/nas/alba/api/device-pair/code")
            .bearer_auth(&g.token),
        200,
    )
    .await;
    let url = "/nas/alba/api/inspirations/ingest";
    status(
        app.post(url)
            .bearer_auth(&g.token)
            .multipart(Form::new().part("image", Part::bytes(vec![0; 32 * 1024 * 1024 + 1]))),
        413,
    )
    .await;
    status(
        app.post(url)
            .bearer_auth(&g.token)
            .json(&json!({"image":STANDARD.encode(b"\0\0\0\x18ftypheic")})),
        422,
    )
    .await;
    let mut container = b"\0\0\0\x18ftypheic".to_vec();
    container.resize(32 * 1024 * 1024, 0);
    let r = call(
        app.post(url).bearer_auth(&g.token).multipart(
            Form::new()
                .part("image", Part::bytes(container))
                .part("preview", Part::bytes(photo(83, ImageFormat::Jpeg)))
                .text("trigger_llm_analysis", "true"),
        ),
    )
    .await;
    // NAS 上没接分析钩子：不能谎称已排上分析，只报"延后"
    assert_eq!(r["llm_analysis_queued"], false);
    assert_eq!(r["llm_analysis_deferred"], true);
    let jobs = call(app.get("/nas/alba/api/jobs").bearer_auth(&g.token)).await;
    assert_eq!(jobs["analyzer_connected"], false);
    assert_eq!(jobs["jobs"][0]["status"], "queued");
    app.close().await;
    let db = Arc::new(FileSyncStore::open(root).unwrap());
    let hook = Arc::new(TestHook(Notify::new()));
    hook.0.notify_one();
    let app = Running::start(
        SyncServer::new("NAS", PairingStore::open(root).unwrap(), db.clone()).with_analyzer(hook),
    )
    .await;
    tokio::time::timeout(Duration::from_secs(10), async {
        while db.jobs().unwrap()[0].status != "done" {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap();
    app.close().await;
}

struct MockCommandHook;

#[async_trait]
impl alba_sync::store::StudioCommandHook for MockCommandHook {
    async fn execute(&self, cmd: &alba_sync::store::StudioCommand) -> alba_model::Result<String> {
        Ok(format!("已执行 {}：{}", cmd.command, cmd.prompt))
    }
}

#[tokio::test]
async fn mobile_remote_review_and_studio_command() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let mut pair = PairingStore::open(root).unwrap();
    pair.set_enabled(true).unwrap();
    let code = pair.create_code().unwrap();
    let grant = pair.exchange(&code.code, "iPhone 沙发遥控", "ios").unwrap();
    let db = Arc::new(FileSyncStore::open(root).unwrap());
    let thumb_bytes = photo(42, ImageFormat::Jpeg);
    db.publish_gallery(
        alba_sync::store::GalleryEntry {
            id: "fin-01".into(),
            filename: "DSC_0042_alba.jpg".into(),
            finished_at: alba_sync::now(),
            recipe_label: Some("晨曦通透".into()),
            ..Default::default()
        },
        Some(&thumb_bytes),
    )
    .unwrap();

    let app = Running::start(
        SyncServer::new("Alba-3090", pair, db.clone()).with_command_hook(Arc::new(MockCommandHook)),
    )
    .await;

    // 1. 鉴权拉取成片列表与缩略图
    status(app.get("/api/gallery/fin-01/thumb"), 401).await;
    let recent = call(app.get("/api/gallery/recent").bearer_auth(&grant.token)).await;
    assert_eq!(recent[0]["id"], "fin-01");
    assert_eq!(recent[0]["thumbnail_url"], "/api/gallery/fin-01/thumb");
    let thumb_resp = app
        .get("/api/gallery/fin-01/thumb")
        .bearer_auth(&grant.token)
        .send()
        .await
        .unwrap();
    assert_eq!(thumb_resp.status(), 200);
    assert_eq!(
        thumb_resp.bytes().await.unwrap().as_ref(),
        thumb_bytes.as_slice()
    );

    // 2. 沙发审片：打 5 星 + 留用旗标
    let reviewed = call(
        app.post("/api/studio/review")
            .bearer_auth(&grant.token)
            .json(&json!({"entryId": "fin-01", "rating": 5, "flag": 1})),
    )
    .await;
    assert_eq!(reviewed["rating"], 5);
    assert_eq!(reviewed["flag"], 1);

    // 3. 远程下发 3090 重算指令并等待异步消费完成
    let queued = call(
        app.post("/api/studio/command")
            .bearer_auth(&grant.token)
            .json(&json!({"command": "redevelop", "targetId": "fin-01", "prompt": "压暗雪峰高光"})),
    )
    .await;
    let cmd_id = queued["id"].as_str().unwrap().to_owned();
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let cmds = call(app.get("/api/studio/commands").bearer_auth(&grant.token)).await;
            if cmds
                .as_array()
                .unwrap()
                .iter()
                .any(|c| c["id"] == cmd_id && c["status"] == "done")
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .unwrap();
    let cmds = call(app.get("/api/studio/commands").bearer_auth(&grant.token)).await;
    assert!(
        cmds[0]["resultSummary"]
            .as_str()
            .unwrap()
            .contains("压暗雪峰高光")
    );
    app.close().await;
}

#[tokio::test]
async fn pending_queues_survive_restart_and_raw_path_stays_private() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let mut pair = PairingStore::open(root).unwrap();
    pair.set_enabled(true).unwrap();
    let code = pair.create_code().unwrap();
    let g = pair.exchange(&code.code, "iPhone", "ios").unwrap();
    let db = Arc::new(FileSyncStore::open(root).unwrap());
    db.publish_gallery(
        alba_sync::store::GalleryEntry {
            id: "fin-07".into(),
            filename: "DSC_0007_alba.jpg".into(),
            finished_at: alba_sync::now(),
            raw_path: Some("D:/私人/照片/DSC_0007.NEF".into()),
            ..Default::default()
        },
        None,
    )
    .unwrap();
    let hook = Arc::new(TestHook(Notify::new()));
    let app =
        Running::start(SyncServer::new("Alba", pair, db.clone()).with_analyzer(hook.clone())).await;

    // 接了分析钩子：如实报已排队
    let r = call(
        app.post("/api/inspirations/ingest")
            .bearer_auth(&g.token)
            .multipart(
                Form::new()
                    .part("image", Part::bytes(photo(7, ImageFormat::Jpeg)))
                    .text("trigger_llm_analysis", "true"),
            ),
    )
    .await;
    assert_eq!(r["llm_analysis_queued"], true);
    assert_eq!(r["llm_analysis_deferred"], false);
    let insp_id = r["id"].as_str().unwrap().to_owned();
    hook.0.notify_one();
    // 同一张再传一次：去重，不重复进待处理队列
    let again = call(
        app.post("/api/inspirations/ingest")
            .bearer_auth(&g.token)
            .multipart(Form::new().part("image", Part::bytes(photo(7, ImageFormat::Jpeg)))),
    )
    .await;
    assert_eq!(again["deduplicated"], true);

    // 手机 API 与 sync.json 都不带本机 RAW 路径
    let recent = call(app.get("/api/gallery/recent").bearer_auth(&g.token)).await;
    assert_eq!(recent[0]["id"], "fin-07");
    assert!(recent[0].get("raw_path").is_none());
    let disk = std::fs::read_to_string(root.join("sync.json")).unwrap();
    assert!(!disk.contains("\"raw_path\""));

    // 打星两次 + 旗标：合并成一条待写回改动
    for body in [
        json!({"entryId":"fin-07","rating":3}),
        json!({"entryId":"fin-07","rating":5}),
        json!({"entryId":"fin-07","flag":1}),
    ] {
        status(
            app.post("/api/studio/review")
                .bearer_auth(&g.token)
                .json(&body),
            200,
        )
        .await;
    }
    let reviews = call(app.get("/api/studio/reviews/pending").bearer_auth(&g.token)).await;
    assert_eq!(reviews.as_array().unwrap().len(), 1);
    assert_eq!(reviews[0]["rating"], 5);
    assert_eq!(reviews[0]["flag"], 1);
    assert!(reviews[0].get("raw_path").is_none());
    let pend = call(app.get("/api/inspirations/pending").bearer_auth(&g.token)).await;
    assert_eq!(pend.as_array().unwrap().len(), 1);
    assert_eq!(pend[0]["inspiration_id"], insp_id.as_str());
    app.close().await;

    // 重启后队列还在；宿主进程能拿到 RAW 路径
    let db = FileSyncStore::open(root).unwrap();
    assert_eq!(
        db.recent().unwrap()[0].raw_path.as_deref(),
        Some("D:/私人/照片/DSC_0007.NEF")
    );
    let reviews = db.list_pending_reviews().unwrap();
    assert_eq!(
        reviews[0].raw_path.as_deref(),
        Some("D:/私人/照片/DSC_0007.NEF")
    );
    let pend = db.list_pending_inspirations().unwrap();
    assert_eq!(pend.len(), 1);
    assert!(db.ack_pending_inspiration(&pend[0].id).unwrap());
    assert!(!db.ack_pending_inspiration(&pend[0].id).unwrap());
    assert!(
        db.ack_pending_review_with_revision(&reviews[0].id, Some(reviews[0].revision))
            .unwrap()
    );
    // 手动重新排队
    let again = db.enqueue_pending_inspiration(&insp_id).unwrap();
    assert_eq!(again.inspiration_id, insp_id);
    drop(db);
    let db = FileSyncStore::open(root).unwrap();
    assert_eq!(db.list_pending_inspirations().unwrap().len(), 1);
    assert!(db.list_pending_reviews().unwrap().is_empty());
}

#[test]
fn old_sync_json_raw_path_is_migrated_out_of_entries() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("sync.json"),
        r#"{"gallery":[{"id":"a","filename":"a.jpg","finished_at":"x","raw_path":"C:/raw/a.CR3","rating":2,"flag":0}]}"#,
    )
    .unwrap();
    let db = FileSyncStore::open(dir.path()).unwrap();
    assert_eq!(
        db.recent().unwrap()[0].raw_path.as_deref(),
        Some("C:/raw/a.CR3")
    );
    db.publish(alba_sync::store::GalleryEntry {
        id: "b".into(),
        ..Default::default()
    })
    .unwrap();
    let disk = std::fs::read_to_string(dir.path().join("sync.json")).unwrap();
    assert!(!disk.contains("\"raw_path\""));
    assert!(disk.contains("C:/raw/a.CR3"));
    let db = FileSyncStore::open(dir.path()).unwrap();
    let a = db
        .recent()
        .unwrap()
        .into_iter()
        .find(|e| e.id == "a")
        .unwrap();
    assert_eq!(a.raw_path.as_deref(), Some("C:/raw/a.CR3"));
    assert_eq!(a.rating, 2);
}

#[tokio::test]
async fn stale_revision_ack_keeps_five_stars_and_review_scope_blocks_commands() {
    let dir = tempfile::tempdir().unwrap();
    let mut pair = PairingStore::open(dir.path()).unwrap();
    pair.set_enabled(true).unwrap();
    let code = pair.create_code().unwrap();
    let g = pair.exchange(&code.code, "PC", "desktop").unwrap();
    let db = Arc::new(FileSyncStore::open(dir.path()).unwrap());
    db.publish_gallery(
        alba_sync::GalleryEntry {
            id: "frame".into(),
            ..Default::default()
        },
        None,
    )
    .unwrap();
    let app = Running::start(SyncServer::new("Alba", pair, db.clone())).await;
    let code = call(
        app.post("/api/v1/pairing/code")
            .json(&json!({"scopes":["review_only"]})),
    )
    .await;
    let phone = call(
        app.post("/api/device-pair/exchange")
            .json(&json!({"code":code["code"],"deviceName":"phone","platform":"ios"})),
    )
    .await;
    assert_eq!(phone["device"]["scopes"], json!(["review_only"]));
    let token = phone["token"].as_str().unwrap();
    for path in ["/api/v1/commands", "/api/studio/command"] {
        status(
            app.post(path)
                .bearer_auth(token)
                .json(&json!({"command":"hetero_batch"})),
            403,
        )
        .await;
    }
    let mut id = String::new();
    for rating in [1, 5] {
        status(
            app.post("/api/studio/review")
                .bearer_auth(token)
                .json(&json!({"entryId":"frame","rating":rating})),
            200,
        )
        .await;
        if rating == 1 {
            let queue = call(app.get("/api/studio/reviews/pending").bearer_auth(&g.token)).await;
            assert_eq!(queue[0]["revision"], 1);
            id = queue[0]["id"].as_str().unwrap().into();
        }
    }
    let missing = app
        .post(&format!("/api/v1/pending-reviews/{id}/ack"))
        .bearer_auth(&g.token)
        .json(&json!({}))
        .send()
        .await
        .unwrap();
    assert_eq!(missing.status(), 400);
    assert_eq!(
        serde_json::from_str::<Value>(&missing.text().await.unwrap()).unwrap()["acked"],
        false
    );
    assert!(!db.ack_pending_review_with_revision(&id, None).unwrap());
    let updated = call(
        app.client
            .patch(format!(
                "{}/api/v1/devices/{}/scopes",
                app.base,
                phone["deviceId"].as_str().unwrap()
            ))
            .json(&json!({"scopes":["commands"]})),
    )
    .await;
    assert_eq!(updated["scopes"], json!(["commands"]));
    let ack = call(
        app.post(&format!("/api/studio/reviews/pending/{id}/ack"))
            .bearer_auth(&g.token)
            .json(&json!({"revision":1})),
    )
    .await;
    assert_eq!(ack["acked"], false);
    let queue = call(app.get("/api/studio/reviews/pending").bearer_auth(&g.token)).await;
    assert_eq!(queue[0]["rating"], 5);
    assert_eq!(queue[0]["revision"], 2);
    assert!(db.ack_pending_review_with_revision(&id, Some(2)).unwrap());
    app.close().await;
}

#[test]
fn independent_stores_keep_pending_updates_and_batch_snapshot() {
    use alba_sync::store::{StudioCommand, StudioReview};
    let dir = tempfile::tempdir().unwrap();
    let a = FileSyncStore::open(dir.path()).unwrap();
    let b = FileSyncStore::open(dir.path()).unwrap();
    a.publish(GalleryEntry {
        id: "x".into(),
        ..Default::default()
    })
    .unwrap();
    let original = fs::read(dir.path().join("sync.json")).unwrap();
    a.review_gallery(StudioReview {
        entry_id: "x".into(),
        rating: Some(1),
        ..Default::default()
    })
    .unwrap();
    let id = a.list_pending_reviews().unwrap()[0].id.clone();
    b.review_gallery(StudioReview {
        entry_id: "x".into(),
        rating: Some(5),
        ..Default::default()
    })
    .unwrap();
    assert!(!a.ack_pending_review_with_revision(&id, Some(1)).unwrap());
    assert_eq!(a.list_pending_reviews().unwrap()[0].rating, Some(5));
    assert_eq!(fs::read(dir.path().join("sync.json")).unwrap(), original);
    let cmd = a
        .enqueue_command(StudioCommand {
            command: "hetero_batch".into(),
            snapshot: Some(alba_sync::BatchSnapshot {
                folder: "private".into(),
                files: vec!["x".into(), "y".into()],
            }),
            ..Default::default()
        })
        .unwrap();
    assert!(!serde_json::to_string(&cmd).unwrap().contains("private"));
    let claimed = a.take_command().unwrap().unwrap();
    assert_eq!(claimed.snapshot.unwrap().files.len(), 2);
    let c = FileSyncStore::open(dir.path()).unwrap();
    assert!(c.take_command().unwrap().is_none());
    a.finish_command_report(
        &cmd.id,
        Ok(alba_sync::CommandReport {
            summary: "partial".into(),
            succeeded: 1,
            failed: 1,
            skipped: 0,
        }),
    )
    .unwrap();
    let reported = a.list_commands(1).unwrap().remove(0);
    assert_eq!(reported.status, "partial_failed");
    assert_eq!((reported.succeeded_count, reported.failed_count), (1, 1));
}

#[test]
fn pending_identity_survives_50_51_100_101_and_restart() {
    use alba_sync::store::StudioReview;
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("same.NEF");
    std::fs::write(&path, b"E009").unwrap();
    let db = FileSyncStore::open(tmp.path()).unwrap();
    let mut first = GalleryEntry {
        id: "first".into(),
        raw_path: Some(path.to_string_lossy().into_owned()),
        ..Default::default()
    };
    first.extra.insert("asset_id".into(), json!("E009"));
    db.publish(first).unwrap();
    db.review_gallery(StudioReview {
        entry_id: "first".into(),
        rating: Some(5),
        ..Default::default()
    })
    .unwrap();
    db.review_gallery(StudioReview {
        entry_id: "first".into(),
        flag: Some(1),
        ..Default::default()
    })
    .unwrap();
    for n in 1..=101 {
        db.publish(GalleryEntry {
            id: n.to_string(),
            ..Default::default()
        })
        .unwrap();
        if [50, 51, 100, 101].contains(&n) {
            let reopened = FileSyncStore::open(tmp.path()).unwrap();
            assert!(!reopened.recent().unwrap().iter().any(|e| e.id == "first"));
            assert_eq!(reopened.get_gallery_item("first").is_some(), n < 100);
            std::fs::write(&path, b"E010").unwrap();
            let rows = reopened.list_pending_reviews().unwrap();
            let p = &rows[0];
            assert_eq!(p.asset_id.as_deref(), Some("E009"));
            assert_eq!(p.raw_path.as_deref(), path.to_str());
            assert_eq!((p.revision, p.rating, p.flag), (2, Some(5), Some(1)));
            assert!(json!(p).get("raw_path").is_none());
        }
    }
}

#[tokio::test]
async fn r17_concurrent_review_conflict_and_review_only_dedup_preserves_metadata() {
    let dir = tempfile::tempdir().unwrap();
    let mut pair = PairingStore::open(dir.path()).unwrap();
    pair.set_enabled(true).unwrap();
    let full_code = pair.create_code().unwrap();
    let full = pair.exchange(&full_code.code, "iPhone-A", "ios").unwrap();
    let db = Arc::new(FileSyncStore::open(dir.path()).unwrap());
    db.publish_gallery(
        GalleryEntry {
            id: "dual-1".into(),
            filename: "DSC_1001.jpg".into(),
            finished_at: alba_sync::now(),
            rating: 5,
            flag: 1,
            revision: 1,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    let app = Running::start(SyncServer::new("Alba", pair, db.clone())).await;

    // 签发第二台受限设备（review_only）
    let ro_code = call(
        app.post("/api/v1/pairing/code")
            .json(&json!({"scopes":["review_only"]})),
    )
    .await;
    let ro = call(
        app.post("/api/device-pair/exchange")
            .json(&json!({"code":ro_code["code"],"deviceName":"iPhone-B","platform":"ios"})),
    )
    .await;
    let ro_token = ro["token"].as_str().unwrap();

    // 1. 初始列表必须带 revision = 1
    let recent = call(app.get("/api/gallery/recent").bearer_auth(&full.token)).await;
    assert_eq!(recent[0]["revision"], 1);
    assert_eq!(recent[0]["rating"], 5);
    assert_eq!(recent[0]["flag"], 1);

    // 2. 设备 A 将评分改为 2 星（仅提交 rating + expectedRevision=1）→ 200 且 revision 递增为 2
    let upd_a = call(
        app.post("/api/studio/review")
            .bearer_auth(&full.token)
            .json(&json!({"entryId":"dual-1","rating":2,"expectedRevision":1})),
    )
    .await;
    assert_eq!(upd_a["rating"], 2);
    assert_eq!(upd_a["flag"], 1);
    assert_eq!(upd_a["revision"], 2);

    // 3. 设备 B 仍持旧修订 expectedRevision=1 提交旧评分或新标记 → 必须返回 409 且不覆盖 2 星
    let conflict_resp = app
        .post("/api/studio/review")
        .bearer_auth(ro_token)
        .json(&json!({"entryId":"dual-1","rating":5,"flag":-1,"expectedRevision":1}))
        .send()
        .await
        .unwrap();
    assert_eq!(conflict_resp.status().as_u16(), 409);
    let conflict_body: Value = conflict_resp.json().await.unwrap();
    assert_eq!(conflict_body["latest"]["rating"], 2);
    assert_eq!(conflict_body["latest"]["flag"], 1);
    assert_eq!(conflict_body["latest"]["revision"], 2);

    // 4. 设备 B 刷新后仅发送改动的 flag=-1 与最新 expectedRevision=2 → 安全合并为 (2 星, flag=-1, rev=3)
    let upd_b = call(
        app.post("/api/studio/review")
            .bearer_auth(ro_token)
            .json(&json!({"entryId":"dual-1","flag":-1,"expectedRevision":2})),
    )
    .await;
    assert_eq!(upd_b["rating"], 2);
    assert_eq!(upd_b["flag"], -1);
    assert_eq!(upd_b["revision"], 3);

    // 5. 受限设备重复上传同一张灵感图不得覆盖已有备注、标签或偏好
    let img_b64 = base64::engine::general_purpose::STANDARD.encode(photo(77, ImageFormat::Png));
    let first = call(
        app.post("/api/inspirations/ingest")
            .bearer_auth(&full.token)
            .json(&json!({
                "image": img_b64,
                "filename": "morning.png",
                "note": "窗边晨光，暗部留细节",
                "tags": ["晨光", "胶片"],
                "sentiment": "like"
            })),
    )
    .await;
    assert_eq!(first["deduplicated"], false);
    assert_eq!(first["note"], "窗边晨光，暗部留细节");

    let dup = call(
        app.post("/api/inspirations/ingest")
            .bearer_auth(ro_token)
            .json(&json!({
                "image": img_b64,
                "filename": "hijack.png",
                "note": "R17 duplicate",
                "tags": ["被覆盖"],
                "sentiment": "dislike"
            })),
    )
    .await;
    assert_eq!(dup["deduplicated"], true);
    assert_eq!(dup["id"], first["id"]);
    assert_eq!(dup["note"], "窗边晨光，暗部留细节");
    assert_eq!(dup["filename"], "morning.png");
    assert_eq!(dup["tags"], json!(["晨光", "胶片"]));
    assert_eq!(dup["sentiment"], "like");

    // 受限设备上传一张全新灵感图仍然正常入库
    let img2_b64 = base64::engine::general_purpose::STANDARD.encode(photo(78, ImageFormat::Png));
    let brand_new = call(
        app.post("/api/inspirations/ingest")
            .bearer_auth(ro_token)
            .json(&json!({
                "image": img2_b64,
                "filename": "fresh.png",
                "note": "受限设备的新灵感",
                "sentiment": "like"
            })),
    )
    .await;
    assert_eq!(brand_new["deduplicated"], false);
    assert_eq!(brand_new["note"], "受限设备的新灵感");

    app.close().await;
}
