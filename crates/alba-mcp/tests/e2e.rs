//! MCP 端到端：真实 rmcp 客户端 ↔ 服务端（内存双工管道），真实 alba-catalog / alba-review，渲染器用 Mock。
//! 每个工具都真调一遍，并验证“改曝光 → 诊断读数跟着变 → 单通道红溢出被抓到”这条闭环。

use std::path::{Path, PathBuf};
use std::sync::Arc;

use alba_catalog::{Catalog, new_id};
use alba_mcp::*;
use alba_model::{AlbaEditRecipe, ColorDomain, ImageF32, Result};
use alba_review::{RgbImage, to_display_srgb8};
use base64::Engine as _;
use rmcp::model::CallToolRequestParams;
use rmcp::service::RunningService;
use rmcp::{RoleClient, ServiceExt};
use serde_json::{Value, json};

/// 640×480 合成场景（线性光）：底部渐变，左上亮块 0.9，右上偏红块 (0.95, 0.3, 0.2)，右下纹理；整体 ×2^曝光。
struct MockRenderer;

impl MockRenderer {
    fn linear(recipe: &AlbaEditRecipe, max_edge: Option<u32>) -> ImageF32 {
        let gain = 2f32.powf(recipe.global.exposure_ev);
        let (w, h) = match max_edge {
            Some(m) if m < 640 => (m, m * 3 / 4),
            _ => (640, 480),
        };
        let mut img = ImageF32::new(w, h, ColorDomain::LinearRec2020);
        for y in 0..h {
            for x in 0..w {
                let (u, v) = (x as f32 / w as f32, y as f32 / h as f32);
                let rgb = if u < 0.25 && v < 0.3 {
                    [0.9, 0.9, 0.9]
                } else if u > 0.7 && v < 0.3 {
                    [0.95, 0.3, 0.2]
                } else if u > 0.6 && v > 0.6 {
                    if (x / 3 + y / 3) % 2 == 0 {
                        [0.5, 0.4, 0.3]
                    } else {
                        [0.05, 0.06, 0.08]
                    }
                } else {
                    let g = 0.02 + 0.5 * u * v;
                    [g, g * 1.05, g * 1.1]
                };
                img.set_pixel(x, y, rgb.map(|c| c * gain));
            }
        }
        img
    }
}

impl PreviewRenderer for MockRenderer {
    fn render_display(
        &self,
        _s: Option<&Path>,
        r: &AlbaEditRecipe,
        m: Option<u32>,
    ) -> Result<RgbImage> {
        Ok(to_display_srgb8(&Self::linear(r, m)))
    }
    fn render_linear(
        &self,
        _s: Option<&Path>,
        r: &AlbaEditRecipe,
        m: Option<u32>,
    ) -> Result<Option<ImageF32>> {
        Ok(Some(Self::linear(r, m)))
    }
}

type Client = RunningService<RoleClient, ()>;

async fn call(client: &Client, name: &str, args: Value) -> Value {
    let params = CallToolRequestParams::new(name.to_owned())
        .with_arguments(args.as_object().cloned().unwrap_or_default());
    let result = client
        .call_tool(params)
        .await
        .unwrap_or_else(|e| panic!("{name} 协议错误：{e:?}"));
    serde_json::to_value(&result).unwrap()
}

fn ok_json(r: &Value) -> Value {
    assert_ne!(r["isError"], json!(true), "工具报错：{r}");
    serde_json::from_str(r["content"][0]["text"].as_str().unwrap()).unwrap()
}

fn image_bytes(r: &Value, i: usize) -> (String, Vec<u8>) {
    let c = &r["content"][i];
    assert_eq!(c["type"], "image");
    (
        c["mimeType"].as_str().unwrap().to_owned(),
        base64::engine::general_purpose::STANDARD
            .decode(c["data"].as_str().unwrap())
            .unwrap(),
    )
}

fn temp_dir() -> PathBuf {
    let d =
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("alba_mcp_e2e_{}", new_id("t")));
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn every_tool_end_to_end() {
    let dir = temp_dir();
    let shots = dir.join("shots");
    std::fs::create_dir_all(&shots).unwrap();
    for i in 0..3u8 {
        std::fs::write(shots.join(format!("IMG_{i}.NEF")), vec![i; 2048]).unwrap();
    }
    let mut catalog = Catalog::open(&dir.join("catalog.db")).unwrap();
    let assets = catalog.import_dir(&shots, &["nef"]).unwrap();
    let mut tpl = AlbaEditRecipe::default();
    tpl.global.contrast = 15.0;
    tpl.global.highlights = -30.0;
    let preset = catalog
        .create_preset("通透 测试预设", &tpl, &["清新".into()])
        .unwrap();
    let surface = Arc::new(CatalogSurface::new(
        catalog,
        MockRenderer,
        dir.join("thumbs"),
    ));

    let (server_io, client_io) = tokio::io::duplex(1 << 22);
    let server = AlbaMcpServer::new(surface.clone());
    let server_task =
        tokio::spawn(async move { server.serve(server_io).await.unwrap().waiting().await });
    let client: Client = ().serve(client_io).await.unwrap();

    // tools/list
    let tools = client.list_all_tools().await.unwrap();
    let names: Vec<String> = tools.iter().map(|t| t.name.to_string()).collect();
    assert_eq!(names, TOOL_NAMES.to_vec());
    for t in &tools {
        assert_eq!(
            t.input_schema.get("type"),
            Some(&json!("object")),
            "{} 的 schema",
            t.name
        );
    }
    let info = client.peer_info().unwrap();
    assert_eq!(info.server_info.as_ref().unwrap().name, "alba-mcp");

    // 图库
    let list = ok_json(&call(&client, "alba_catalog_list", json!({})).await);
    assert_eq!(list.as_array().unwrap().len(), 3);
    let a0 = assets[0].asset_id.to_string();
    let found = ok_json(&call(&client, "alba_catalog_search", json!({"query": "IMG_1"})).await);
    assert_eq!(found.as_array().unwrap().len(), 1);
    let upd = ok_json(
        &call(
            &client,
            "alba_catalog_update",
            json!({"asset_ids": [a0], "rating": 5, "flag": 1, "color_label": "red"}),
        )
        .await,
    );
    assert_eq!(upd[0]["rating"], 5);
    let five = ok_json(&call(&client, "alba_catalog_list", json!({"min_rating": 5})).await);
    assert_eq!(five.as_array().unwrap().len(), 1);
    let a2 = assets[2].asset_id.to_string();
    ok_json(
        &call(
            &client,
            "alba_catalog_update",
            json!({"asset_ids": [a2], "trashed": true}),
        )
        .await,
    );
    assert_eq!(
        ok_json(&call(&client, "alba_catalog_list", json!({})).await)
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        ok_json(&call(&client, "alba_catalog_list", json!({"scope": "trashed"})).await)
            .as_array()
            .unwrap()
            .len(),
        1
    );
    ok_json(
        &call(
            &client,
            "alba_catalog_update",
            json!({"asset_ids": [a2], "trashed": false}),
        )
        .await,
    );

    // 相册（重名可建）
    let al = ok_json(
        &call(
            &client,
            "alba_album_manage",
            json!({"action": "create", "name": "精选"}),
        )
        .await,
    );
    ok_json(
        &call(
            &client,
            "alba_album_manage",
            json!({"action": "create", "name": "精选"}),
        )
        .await,
    );
    let album_id = al[0]["album_id"].as_str().unwrap().to_owned();
    let added = ok_json(
        &call(
            &client,
            "alba_album_manage",
            json!({"action": "add", "album_id": album_id, "asset_ids": [a0]}),
        )
        .await,
    );
    assert_eq!(added[0]["item_count"], 1);
    assert_eq!(
        ok_json(&call(&client, "alba_album_manage", json!({"action": "list"})).await)
            .as_array()
            .unwrap()
            .len(),
        2
    );
    let in_album =
        ok_json(&call(&client, "alba_catalog_list", json!({"album_id": album_id})).await);
    assert_eq!(in_album[0]["asset_id"], a0);

    for (args, needle) in [
        (
            json!({"asset_id":"nonexistent-id","patch":{}}),
            "找不到照片：nonexistent-id",
        ),
        (
            json!({"asset_id":a0,"patch":{"global":{"exposur_ev":1}}}),
            "exposur_ev",
        ),
        (
            json!({"asset_id":a0,"patch":{"global":{"exposure_ev":99}}}),
            "[-10, 10]",
        ),
        (json!({"asset_id":a0,"patchh":{}}), "未知参数键"),
    ] {
        let error = call(&client, "alba_recipe_patch", args).await;
        assert_eq!(error["isError"], true, "{error}");
        assert!(
            error["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains(needle),
            "{error}"
        );
    }
    // 配方：先 patch（照片还没配方 → 自动建根版本），再分支、套预设、管理
    let got = ok_json(&call(&client, "alba_recipe_get", json!({"asset_id": a0})).await);
    assert!(got["recipe"].is_null());
    let root = ok_json(
        &call(
            &client,
            "alba_recipe_patch",
            json!({"asset_id": a0, "patch": {"global": {"contrast": 8.0}}}),
        )
        .await,
    );
    let root_id = root["recipe_id"].as_str().unwrap().to_owned();
    assert_eq!(root["global"]["contrast"], 8.0);
    let bright = ok_json(
        &call(&client, "alba_recipe_branch", json!({"from_recipe_id": root_id, "label": "提亮+1EV", "patch": {"global": {"exposure_ev": 1.0}}})).await,
    );
    let bright_id = bright["recipe_id"].as_str().unwrap().to_owned();
    assert_eq!(bright["parent_recipe_id"], root_id);
    let masked = ok_json(
        &call(
            &client,
            "alba_recipe_patch",
            json!({"recipe_id": bright_id, "as_branch": true, "label": "压天空",
                   "patch": {"filters": [{"id": "g1", "shape": {"kind": "graduated", "start": [0.5, 0.0], "end": [0.5, 0.4]}, "adjust": {"exposure_ev": -0.7}}],
                             "regions": [{"id": "sky", "selector": {"label": "sky", "model": "segformer-b0"}, "adjust": {"highlights": -50.0}}],
                             "luts": [{"id": "l1", "source": "sha256:ab", "strength": 0.35}]}}),
        )
        .await,
    );
    assert_eq!(masked["parent_recipe_id"], bright_id);
    assert_eq!(masked["filters"][0]["shape"]["kind"], "graduated");
    assert_eq!(masked["regions"][0]["selector"]["label"], "sky");
    let from_preset = ok_json(
        &call(
            &client,
            "alba_recipe_branch",
            json!({"asset_id": a0, "preset_id": preset.preset_id, "set_head": false}),
        )
        .await,
    );
    assert_eq!(from_preset["global"]["highlights"], -30.0);
    assert_eq!(from_preset["provenance"]["author"], "preset");
    let tree = ok_json(&call(&client, "alba_recipe_get", json!({"asset_id": a0})).await);
    assert_eq!(tree["tree"].as_array().unwrap().len(), 4);
    assert_eq!(
        tree["recipe"]["recipe_id"], masked["recipe_id"],
        "as_branch 的新支成为当前版本"
    );
    let trashed = ok_json(
        &call(
            &client,
            "alba_recipe_manage",
            json!({"action": "trash", "recipe_id": from_preset["recipe_id"]}),
        )
        .await,
    );
    assert!(
        trashed["tree"]
            .as_array()
            .unwrap()
            .iter()
            .any(|n| !n["deleted_at_ms"].is_null())
    );
    ok_json(
        &call(
            &client,
            "alba_recipe_manage",
            json!({"action": "restore", "recipe_id": from_preset["recipe_id"]}),
        )
        .await,
    );
    ok_json(
        &call(
            &client,
            "alba_recipe_manage",
            json!({"action": "set_head", "recipe_id": bright_id}),
        )
        .await,
    );
    // 侧车同步写在原片旁
    let sidecar = alba_catalog::sidecar_path_for(&shots.join("IMG_0.NEF"));
    let sc: Value = serde_json::from_str(&std::fs::read_to_string(&sidecar).unwrap()).unwrap();
    assert_eq!(sc["recipes"].as_array().unwrap().len(), 4);
    assert_eq!(sc["head_recipe_id"], bright_id);

    // 看图：轻拼图
    let sheet = call(
        &client,
        "alba_review_sheet",
        json!({"targets": [{"recipe_id": root_id, "label": "A root"}, {"recipe_id": bright_id}, {"recipe_id": masked["recipe_id"]}, {"asset_id": a0}]}),
    )
    .await;
    let meta = ok_json(&sheet);
    let (mime, jpeg) = image_bytes(&sheet, 1);
    assert_eq!(mime, "image/jpeg");
    assert!(jpeg.len() <= 145_000 && meta["bytes"].as_u64().unwrap() as usize == jpeg.len());
    assert_eq!(
        alba_review::decode_image(&jpeg).unwrap().dimensions(),
        (1120, 810)
    );
    assert_eq!(meta["cells"].as_array().unwrap().len(), 4);
    // 中档：每版一张
    let med = call(
        &client,
        "alba_review_sheet",
        json!({"tier": "medium", "targets": [{"recipe_id": root_id}, {"recipe_id": bright_id}]}),
    )
    .await;
    assert_eq!(med["content"].as_array().unwrap().len(), 3);

    // 100% 裁片：自动三块 + 指定一块，逐像素核对原渲染
    let crops = call(&client, "alba_review_crops", json!({"target": {"recipe_id": root_id}, "tile_px": 192, "boxes": [{"x": 600, "y": 470, "label": "corner"}], "auto": true})).await;
    let cmeta = ok_json(&crops);
    let (mime, webp) = image_bytes(&crops, 1);
    assert_eq!(mime, "image/webp");
    let tiles: Vec<alba_review::CropTile> =
        serde_json::from_value(cmeta["sheet"]["tiles"].clone()).unwrap();
    assert_eq!(tiles.len(), 4);
    assert_eq!(
        (tiles[0].crop.x, tiles[0].crop.y),
        (448, 288),
        "越界框自动挪进图内"
    );
    let reference = to_display_srgb8(&MockRenderer::linear(
        &serde_json::from_value(root.clone()).unwrap(),
        None,
    ));
    assert_eq!(
        alba_review::verify_crop_sheet(&webp, &reference, &tiles).unwrap(),
        0
    );
    assert_eq!(cmeta["auto"][0]["kind"], "highlight");

    // 诊断：根版本无溢出；+1EV 版本红块只红通道 >1.0
    let d0 = ok_json(
        &call(
            &client,
            "alba_review_diagnostics",
            json!({"recipe_id": root_id}),
        )
        .await,
    );
    assert_eq!(d0["diagnostics"]["linear"]["over_any_frac"], 0.0);
    let d1 = ok_json(
        &call(
            &client,
            "alba_review_diagnostics",
            json!({"recipe_id": bright_id}),
        )
        .await,
    );
    let over = &d1["diagnostics"]["linear"]["over_frac"];
    assert!(
        over[0].as_f64().unwrap() > over[1].as_f64().unwrap(),
        "红通道溢出多于绿：{over}"
    );
    assert!(over[1].as_f64().unwrap() > 0.0, "亮块三通道都溢出");
    assert!(
        d1["diagnostics"]["output"]["clip_frac"][0]
            .as_f64()
            .unwrap()
            > d1["diagnostics"]["output"]["clip_all_frac"]
                .as_f64()
                .unwrap()
    );
    assert!(d1["summary_zh"].as_str().unwrap().contains("线性段"));

    // 预设、灵感
    let ps = ok_json(&call(&client, "alba_presets_search", json!({"query": "通透"})).await);
    assert_eq!(ps[0]["preset_id"], preset.preset_id);
    let p1 = ok_json(
        &call(
            &client,
            "alba_presets_search",
            json!({"preset_id": preset.preset_id}),
        )
        .await,
    );
    assert_eq!(p1[0]["template"]["global"]["contrast"], 15.0);
    let png_path = dir.join("ref.png");
    reference.save(&png_path).unwrap();
    let ins = ok_json(
        &call(
            &client,
            "alba_inspirations_add",
            json!({"image_path": png_path, "title": "冷调晨雾", "tags": ["冷调"], "style_card": {"mood": "静谧"}, "embedding": [0.1, 0.9, 0.0], "embedding_model": "siglip2-base"}),
        )
        .await,
    );
    assert_eq!(
        ins["sha256"],
        alba_catalog::sha256_hex(&std::fs::read(&png_path).unwrap())
    );
    assert!(Path::new(ins["thumb_path"].as_str().unwrap()).exists());
    let b64 = base64::engine::general_purpose::STANDARD
        .encode(alba_review::encode_jpeg(&reference, 80).unwrap());
    ok_json(
        &call(
            &client,
            "alba_inspirations_add",
            json!({"image_base64": b64, "title": "暖调", "embedding": [0.9, 0.1, 0.0]}),
        )
        .await,
    );
    let near = ok_json(
        &call(
            &client,
            "alba_inspirations_search",
            json!({"vector": [0.0, 1.0, 0.0], "limit": 1}),
        )
        .await,
    );
    assert_eq!(near[0]["title"], "冷调晨雾");
    let by_text = ok_json(
        &call(
            &client,
            "alba_inspirations_search",
            json!({"query": "静谧"}),
        )
        .await,
    );
    assert_eq!(by_text.as_array().unwrap().len(), 1);

    // 品味：几选一
    let cmp = ok_json(&call(&client, "alba_taste_record_choice", json!({"scene": "forest_water", "chosen_recipe_id": bright_id, "rejected_recipe_ids": [root_id]})).await);
    assert_eq!(cmp["scene"], "forest_water");
    assert_eq!(cmp["rejected_recipe_ids"][0], root_id);

    // 作业
    let job = ok_json(
        &call(
            &client,
            "alba_jobs_submit",
            json!({"kind": "export", "spec": {"assets": [a0], "format": "jpeg"}, "total": 1}),
        )
        .await,
    );
    let st = ok_json(
        &call(
            &client,
            "alba_jobs_status",
            json!({"job_id": job["job_id"]}),
        )
        .await,
    );
    assert_eq!(st[0]["status"], "queued");
    assert_eq!(
        ok_json(&call(&client, "alba_jobs_status", json!({"status": "queued"})).await)
            .as_array()
            .unwrap()
            .len(),
        1
    );

    // 信息与报错如实返回
    let info = ok_json(&call(&client, "alba_server_info", json!({})).await);
    assert_eq!(info["tools"].as_array().unwrap().len(), TOOL_NAMES.len());
    let bad = call(&client, "alba_recipe_get", json!({"recipe_id": "不存在"})).await;
    assert_eq!(bad["isError"], true);
    assert!(
        bad["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("找不到")
    );
    let bad_args = call(&client, "alba_catalog_list", json!({"min_rating": "五星"})).await;
    assert_eq!(bad_args["isError"], true);
    let unknown = client
        .call_tool(CallToolRequestParams::new("alba_no_such_tool"))
        .await;
    assert!(unknown.is_err());

    client.cancel().await.unwrap();
    let _ = server_task.await;
    drop(surface);
    std::fs::remove_dir_all(&dir).unwrap();
}
