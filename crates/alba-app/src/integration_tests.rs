use super::*;
use alba_model::{AlbaEditRecipe, AssetId, RecipeId, ToneMapper};
use serde_json::json;
use std::path::{Path, PathBuf};

fn fixture(dir: &Path) -> PathBuf {
    let path = dir.join("source.png");
    image::ImageBuffer::from_fn(80, 48, |x, y| {
        image::Rgb([10000u16 + x as u16, 12000 + y as u16, 14000])
    })
    .save(&path)
    .unwrap();
    path
}

#[test]
fn r8_late_400_step_save_cannot_undo_three_step_commit() {
    late_400_step_save(false);
}

#[test]
fn r9_cross_session_process_tickets_in_five_rounds() {
    for _ in 0..5 {
        late_400_step_save(true);
    }
}

fn late_400_step_save(cross_session: bool) {
    use std::sync::mpsc;
    let temp = tempfile::tempdir().unwrap();
    let raw = fixture(temp.path());
    let asset = canonical_asset_id(&raw).unwrap();
    let write = |ticket: SidecarWriteGuard, count: usize, ev: f32| {
        let mut r = AlbaEditRecipe::new(asset.clone(), RecipeId::new("branch"));
        r.global.exposure_ev = ev;
        let steps: Vec<_> = (1..=count)
            .map(|i| json!({"id":i, "exposure_ev":if i == count {ev} else {2.05}}))
            .collect();
        r.extra.insert("storyboard_steps".into(), json!(steps));
        r.extra.insert("storyboard_index".into(), json!(count));
        write_sidecar_recipe_guarded(&raw, Some(asset.as_str()), &r, true, Some(&ticket)).unwrap()
    };
    let sc = alba_catalog::sidecar_path_for(&raw);
    std::thread::scope(|scope| {
        let (started, ready) = mpsc::channel();
        let (committed, wait) = mpsc::channel();
        let save = &write;
        let a = scope.spawn(move || {
            let mut first = next_process_write_guard();
            if cross_session {
                first = first.with_client("alba-ui-A".into(), 1);
            }
            started.send(first.clone()).unwrap();
            wait.recv().unwrap();
            save(first, 400, 0.)
        });
        let first = ready.recv().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(2));
        let mut second = next_process_write_guard();
        if cross_session {
            second = second.with_client("alba-ui-B".into(), 1);
        } else {
            assert_eq!(first.session_id, second.session_id);
            assert!(first.write_seq < second.write_seq);
        }
        assert_eq!(first.process_session_id, second.process_session_id);
        assert!(first.process_write_seq < second.process_write_seq);
        assert_eq!(
            write(second.clone(), 3, 0.5),
            SidecarWriteStatus::Written {
                recipe_id: "branch".into(),
                branch_revision: 1,
            }
        );
        let bytes = std::fs::read(&sc).unwrap();
        committed.send(()).unwrap();
        assert_eq!(
            a.join().unwrap(),
            SidecarWriteStatus::StaleIgnored {
                recipe_id: "branch".into(),
                applied_seq: second.write_seq,
                branch_revision: 1,
            }
        );
        assert_eq!(std::fs::read(&sc).unwrap(), bytes);
    });
    let head = read_sidecar_head_recipe(&raw).unwrap();
    assert_eq!(head.global.exposure_ev, 0.5);
    assert_eq!(head.extra["storyboard_steps"].as_array().unwrap().len(), 3);
    assert_eq!(head.extra["storyboard_index"], 3);
}

#[test]
fn r9_cross_process_reload_reopen_and_external_commit() {
    let temp = tempfile::tempdir().unwrap();
    let raw = fixture(temp.path());
    let asset = canonical_asset_id(&raw).unwrap();
    let path = alba_catalog::sidecar_path_for(&raw);
    let save = |guard: Option<&SidecarWriteGuard>, ev| {
        let mut recipe = AlbaEditRecipe::new(asset.clone(), RecipeId::new("edit"));
        recipe.global.exposure_ev = ev;
        recipe
            .extra
            .insert("_alba_write_guard".into(), json!({"branch_revision": 999}));
        write_sidecar_recipe_guarded(&raw, Some(asset.as_str()), &recipe, true, guard).unwrap()
    };
    let request = |id: &str, base| SidecarWriteGuard {
        session_id: format!("ui-{id}"),
        write_seq: 1,
        process_session_id: Some(format!("process-{id}")),
        process_write_seq: Some(1),
        expected_branch_revision: base,
    };
    let late = request("A", Some(0));
    assert!(matches!(
        save(Some(&request("B", Some(0))), 0.5),
        SidecarWriteStatus::Written {
            branch_revision: 1,
            ..
        }
    ));
    let before = std::fs::read(&path).unwrap();
    assert!(matches!(
        save(Some(&late), 0.),
        SidecarWriteStatus::StaleIgnored {
            branch_revision: 1,
            ..
        }
    ));
    assert_eq!(std::fs::read(&path).unwrap(), before);
    let head = read_sidecar_head_recipe(&raw).unwrap();
    assert_eq!(head.global.exposure_ev, 0.5);
    let revision = sidecar_branch_revision(&head);
    assert_eq!(revision, 1);
    let mut reopened = request("C", Some(revision));
    assert!(matches!(
        save(Some(&reopened), 1.),
        SidecarWriteStatus::Written {
            branch_revision: 2,
            ..
        }
    ));
    reopened.write_seq = 2;
    reopened.process_write_seq = Some(2);
    assert!(matches!(
        save(Some(&reopened), 1.5),
        SidecarWriteStatus::Written {
            branch_revision: 3,
            ..
        }
    ));
    assert!(matches!(
        save(Some(&request("external", None)), 2.),
        SidecarWriteStatus::Written {
            branch_revision: 4,
            ..
        }
    ));
    assert!(matches!(
        save(None, 2.5),
        SidecarWriteStatus::Written {
            branch_revision: 5,
            ..
        }
    ));
    assert_eq!(
        sidecar_branch_revision(&read_sidecar_head_recipe(&raw).unwrap()),
        5
    );
}

#[test]
fn r9_legacy_guard_starts_at_revision_zero_and_keeps_client_order() {
    let temp = tempfile::tempdir().unwrap();
    let raw = fixture(temp.path());
    let mut old = AlbaEditRecipe::new(canonical_asset_id(&raw).unwrap(), RecipeId::new("legacy"));
    old.extra.insert(
        "_alba_write_guard".into(),
        json!({"session_id":"old","write_seq":9}),
    );
    let path = alba_catalog::sidecar_path_for(&raw);
    std::fs::write(&path, old.to_json().unwrap()).unwrap();
    assert_eq!(
        sidecar_branch_revision(&read_sidecar_head_recipe(&raw).unwrap()),
        0
    );
    let guard: SidecarWriteGuard =
        serde_json::from_value(old.extra["_alba_write_guard"].clone()).unwrap();
    let before = std::fs::read(&path).unwrap();
    assert!(matches!(
        write_sidecar_recipe_guarded(&raw, None, &old, true, Some(&guard)).unwrap(),
        SidecarWriteStatus::StaleIgnored {
            applied_seq: 9,
            branch_revision: 0,
            ..
        }
    ));
    assert_eq!(std::fs::read(&path).unwrap(), before);
    let fresh = next_process_write_guard()
        .with_client("new".into(), 1)
        .with_expected_revision(0);
    assert!(matches!(
        write_sidecar_recipe_guarded(&raw, None, &old, true, Some(&fresh)).unwrap(),
        SidecarWriteStatus::Written {
            branch_revision: 1,
            ..
        }
    ));
    let saved = read_sidecar_head_recipe(&raw).unwrap();
    let metadata = &saved.extra["_alba_write_guard"];
    assert_eq!(
        metadata["process_session_id"],
        fresh.process_session_id.unwrap()
    );
    assert_eq!(
        metadata["process_write_seq"],
        fresh.process_write_seq.unwrap()
    );
    assert_eq!(metadata["branch_revision"], 1);
    assert!(metadata.get("expected_branch_revision").is_none());
}

#[test]
fn r8_branch_tickets_retry_and_reopen() {
    let temp = tempfile::tempdir().unwrap();
    let raw = fixture(temp.path());
    let asset = canonical_asset_id(&raw).unwrap();
    let sc = alba_catalog::sidecar_path_for(&raw);
    let write = |branch: &str, session: &str, write_seq, expected, ev, head| {
        let mut recipe = AlbaEditRecipe::new(asset.clone(), RecipeId::new(branch));
        recipe.global.exposure_ev = ev;
        let guard = SidecarWriteGuard {
            session_id: session.into(),
            write_seq,
            ..Default::default()
        };
        write_sidecar_recipe_guarded(&raw, Some(expected), &recipe, head, Some(&guard))
    };
    let id = asset.as_str();
    std::thread::scope(|scope| {
        for (branch, seq) in [("a", 2), ("b", 1)] {
            let save = &write;
            scope.spawn(move || {
                assert!(matches!(
                    save(branch, "s", seq, id, 0., branch == "a").unwrap(),
                    SidecarWriteStatus::Written { .. }
                ))
            });
        }
    });
    let before = std::fs::read(&sc).unwrap();
    assert!(matches!(
        write("b", "s", 1, id, 5., true).unwrap(),
        SidecarWriteStatus::StaleIgnored { applied_seq: 1, .. }
    ));
    let mut stale = AlbaEditRecipe::new(asset.clone(), RecipeId::new("a"));
    stale.parent_recipe_id = Some(RecipeId::new("former-parent"));
    let old = SidecarWriteGuard {
        session_id: "s".into(),
        write_seq: 1,
        ..Default::default()
    };
    assert!(matches!(
        write_sidecar_recipe_guarded(&raw, Some(id), &stale, true, Some(&old)).unwrap(),
        SidecarWriteStatus::StaleIgnored { applied_seq: 2, .. }
    ));
    assert!(write("a", "s", 3, "wrong", 1., true).is_err());
    assert_eq!(before, std::fs::read(&sc).unwrap());
    assert!(matches!(
        write("a", "s", 3, id, 1., true).unwrap(),
        SidecarWriteStatus::Written { .. }
    ));
    assert_eq!(
        read_sidecar_head_recipe(&raw).unwrap().extra["_alba_write_guard"]["write_seq"],
        3
    );
    assert!(matches!(
        write("a", "new", 1, id, -1., true).unwrap(),
        SidecarWriteStatus::Written { .. }
    ));
    let head = read_sidecar_head_recipe(&raw).unwrap();
    assert_eq!(head.global.exposure_ev, -1.);
    assert_eq!(head.extra["_alba_write_guard"]["session_id"], "new");
    assert_eq!(read_sidecar_file(&raw).unwrap().unwrap().recipes.len(), 2);
}

#[test]
fn sidecar_concurrent_branches_and_legacy_head() {
    let temp = tempfile::tempdir().unwrap();
    let path = fixture(temp.path());
    let sc = alba_catalog::sidecar_path_for(&path);
    let old = AlbaEditRecipe::new(canonical_asset_id(&path).unwrap(), RecipeId::new("legacy"));
    std::fs::write(&sc, old.to_json().unwrap()).unwrap();
    assert_eq!(read_sidecar_head_recipe(&sc).unwrap(), old);
    std::thread::scope(|scope| {
        for ev in 1..=8 {
            let path = &path;
            scope.spawn(move || {
                let mut r = AlbaEditRecipe::new(AssetId::new("test"), RecipeId::new("ui_active"));
                r.global.exposure_ev = ev as f32;
                write_sidecar_branch_atomic(path, &r).unwrap();
            });
        }
    });
    let mut file = read_sidecar_file(&path).unwrap().unwrap();
    assert_eq!(file.recipes.len(), 9);
    let id = canonical_asset_id(&path).unwrap();
    assert!(file.recipes.iter().all(|r| r.asset_id == id));
    file.head_recipe_id = Some(file.recipes[1].recipe_id.clone());
    file.trashed
        .insert(file.recipes[1].recipe_id.to_string(), 1);
    file.rating = 4;
    file.extra.insert("future".into(), json!(true));
    std::fs::write(&sc, serde_json::to_vec(&file).unwrap()).unwrap();
    assert_eq!(read_sidecar_head_recipe(&path).unwrap(), file.recipes[8]);
    write_sidecar_atomic(&path, &AlbaEditRecipe::default()).unwrap();
    let reread = read_sidecar_file(&path).unwrap().unwrap();
    assert_eq!(reread.rating, 4);
    assert_eq!(reread.extra["future"], true);
    assert_eq!(reread.trashed, file.trashed);
}

#[test]
fn v2_bitmap_real_png16_and_exposure() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let flow_path = dir.path().join("desktop.alba-flow.json");
    std::fs::write(&flow_path,serde_json::to_vec(&json!({
        "schema":"alba-flow/v2","recipe":{"exposureEv":2.0,"toneMapper":"neutral","future":{"key":7}},
        "opticalLab":{"enabled":false,"filmStock":"portra-400"},"export":{"format":"png16"},"unknown":"field"
    })).unwrap()).unwrap();
    let mut flow = AlbaWorkflow::load_file(&flow_path).unwrap();
    assert_eq!(flow.recipe.global.exposure_ev, 2.);
    assert_eq!(flow.recipe.global.tone_mapper, ToneMapper::Neutral);
    assert_eq!(flow.optical_lab.as_ref().unwrap().film_preset, "portra-400");
    let json = serde_json::to_value(&flow).unwrap();
    assert_eq!(json["unknown"], "field");
    assert_eq!(json["recipe"]["future"]["key"], 7);
    let out = dir.path().join("out.png");
    let run = run_workflow_on_file(&flow, &path, &out, Some(40), false).unwrap();
    assert_eq!((run.width, run.height), (40, 24));
    let bytes = std::fs::read(&out).unwrap();
    assert_eq!(&bytes[..4], b"\x89PNG");
    assert_eq!(bytes[24], 16);
    let bright = image::open(&out).unwrap().into_rgb16();
    flow.recipe.global.exposure_ev = 0.;
    let dark = run_workflow_on_file(&flow, &path, &out, Some(40), false).unwrap();
    let dark = image::open(dark.output_path).unwrap().into_rgb16();
    assert!(bright[(0, 0)][0] > dark[(0, 0)][0] * 3 / 2);
    let linear = develop_raw_to_linear(&path, &flow.recipe, &Default::default()).unwrap();
    assert_ne!(linear.data[0], linear.data[3]);
}

#[test]
fn nested_v2_applies_all_edit_groups_once() {
    let flow:AlbaWorkflow=serde_json::from_value(json!({
        "recipe":{"global":{"temp_kelvin":6150,"exposure_ev":1.25,"denoise_color":8,"grain_amount":11,"lut_id":"kodak-2383","lut_strength":35},
        "masks":[{"kind":"ai_sky","adjustments":{"exposureEv":-1}}],"hsl":{"red":{"hue":10,"sat":5}},
        "spots":[{"x":0.3,"y":0.1,"opacity":70}],"color_grading":{"shadows":{"hue":220,"sat":8}},
        "tone_curve":{"rgb":[{"x":0,"y":0},{"x":1,"y":0.9}]}},
        "optical_lab":{"film_enabled":true,"enabled":true,"film_preset":"velvia-50","dir_inhibition":45}
    })).unwrap();
    let r = &flow.recipe;
    assert_eq!(r.global.temperature_k, Some(6150.));
    assert_eq!(r.detail.color_denoise, 8.);
    assert_eq!(r.effects.grain_amount, 11.);
    assert_eq!(r.luts[0].strength, 0.35);
    assert_eq!(r.global.hsl[0].hue_shift_deg, 3.);
    assert_eq!(r.global.color_grading.shadows.hue_deg, 220.);
    assert_eq!(r.global.tone_curve.luma[1], [1., 0.9]);
    assert_eq!(r.spots[0].opacity, 0.7);
    assert_eq!(r.filters[0].adjust.exposure_ev, -1.);
    assert_eq!(flow.optical_lab.as_ref().unwrap().dir_matrix_strength, 0.45);
    let next: AlbaWorkflow = serde_json::from_value(serde_json::to_value(&flow).unwrap()).unwrap();
    assert_eq!(next.recipe, *r);
}

#[test]
fn exr_and_ultra_hdr_carry_crop() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let flow: AlbaWorkflow = serde_json::from_value(
        json!({"recipe":{"geometry":{"crop":{"x":0.25,"y":0.,"w":0.5,"h":1.}}}}),
    )
    .unwrap();
    let opts = DevelopOptions {
        prefer_gpu: false,
        ..Default::default()
    };
    let (p, w, h, _) = export_raw_pro(
        &path,
        &flow.recipe,
        &dir.path().join("crop.exr"),
        &opts,
        "exr",
        90,
        None,
    )
    .unwrap();
    assert_eq!((w, h), (40, 48));
    let bytes = std::fs::read(p).unwrap();
    assert_eq!(&bytes[..4], &[0x76, 0x2f, 0x31, 1]);
    let key = b"dataWindow\0box2i\0";
    let start = bytes.windows(key.len()).position(|s| s == key).unwrap() + key.len() + 4;
    let data = &bytes[start..start + 16];
    assert_eq!(i32::from_le_bytes(data[8..12].try_into().unwrap()), 39);
    assert_eq!(i32::from_le_bytes(data[12..].try_into().unwrap()), 47);
    let (p, w, h, _, _) = export_ultra_hdr_raw(
        &path,
        &flow.recipe,
        &dir.path().join("hdr.jpg"),
        &opts,
        90,
        None,
    )
    .unwrap();
    let bytes = std::fs::read(p).unwrap();
    assert!(bytes.windows(6).any(|s| s == b"Exif\0\0"));
    let hdr = alba_masterlab::decode_and_reconstruct_hdr(&bytes, 3.)
        .unwrap()
        .hdr;
    assert_eq!((w, h), (40, 48));
    assert_eq!((hdr.width, hdr.height), (w, h));
}

#[test]
fn simultaneous_pro_exports_never_clobber() {
    let dir = tempfile::tempdir().unwrap();
    let input = fixture(dir.path());
    let out = dir.path().join("same.psd");
    let save = |ev| {
        let mut r = AlbaEditRecipe::default();
        r.global.exposure_ev = ev;
        export_raw_pro(&input, &r, &out, &Default::default(), "psd16", 92, Some(40))
            .unwrap()
            .0
    };
    let (a, b) = rayon::join(|| save(0.), || save(1.));
    assert_ne!(a, b);
    assert_ne!(std::fs::read(a).unwrap(), std::fs::read(b).unwrap());
    for fmt in pro_ops::EXPORT_FORMAT_NAMES {
        assert!(pro_ops::normalize_format(fmt).is_ok());
    }
}

#[tokio::test]
async fn ai_steps_commit_only_after_success() {
    use alba_llm::{ToolCall, ToolContext, ToolExecutor};
    let temp = tempfile::tempdir().unwrap();
    let path = fixture(temp.path());
    let executor = DarkroomToolExecutor::new(
        path.clone(),
        Default::default(),
        Default::default(),
        true,
        "local",
    );
    let ctx = ToolContext {
        session_id: "test".into(),
        step: 1,
        cancel: Default::default(),
    };
    let call = |name: &str, arguments| ToolCall {
        name: name.into(),
        arguments,
        id: "call".into(),
        signature: None,
    };
    assert!(
        !executor
            .execute(
                &call("update_recipe", json!({"exposure_ev":0.5,"note":"提亮"})),
                &ctx
            )
            .await
            .is_error
    );
    assert!(
        !executor
            .execute(
                &call(
                    "apply_optical_lab",
                    json!({"config":{"filmEnabled":true,"filmPreset":"portra400"}})
                ),
                &ctx
            )
            .await
            .is_error
    );
    let steps = executor.executed_steps();
    assert_eq!(steps.len(), 2);
    assert_eq!(steps[0].rationale, "提亮");
    assert_eq!(steps[1].before_recipe, steps[0].after_recipe);
    assert_eq!(
        read_sidecar_head_recipe(&path).unwrap(),
        steps[1].after_recipe
    );
    std::fs::write(alba_catalog::sidecar_path_for(&path), "{").unwrap();
    assert!(
        executor
            .execute(&call("add_local_mask", json!({"kind":"ai_sky"})), &ctx)
            .await
            .is_error
    );
    assert_eq!(executor.executed_steps().len(), 2);
}

#[test]
fn avif_bit_depth_and_gamut_are_explicit() {
    let dir = tempfile::tempdir().unwrap();
    let input = fixture(dir.path());
    let out = dir.path().join("out.avif");
    for (name, bits) in [
        ("avif", 10),
        ("avif8", 8),
        ("avif10-p3", 10),
        ("avif10_pq", 10),
        ("avif-hlg", 10),
    ] {
        let (p, w, h, _) = export_raw_pro(
            &input,
            &Default::default(),
            &out,
            &Default::default(),
            name,
            80,
            Some(40),
        )
        .unwrap();
        let info = alba_pro_export::inspect_avif(&std::fs::read(p).unwrap()).unwrap();
        assert_eq!(info.seq.bit_depth, bits);
        assert_eq!((info.width, info.height), (w, h));
        assert_eq!((w, h), (40, 24));
    }
    for domain in [
        alba_model::ColorDomain::AdobeRgb,
        alba_model::ColorDomain::ProPhotoRgb,
    ] {
        let opts = DevelopOptions {
            output_domain: domain,
            ..Default::default()
        };
        assert!(
            export_raw_pro(&input, &Default::default(), &out, &opts, "avif", 80, None).is_err()
        );
    }
}

#[test]
fn builtin_looks_are_ordered_and_optical_preview_uses_base() {
    let dir = tempfile::tempdir().unwrap();
    let input = fixture(dir.path());
    let opts = DevelopOptions {
        prefer_gpu: false,
        ..Default::default()
    };
    let mut r = AlbaEditRecipe::default();
    let plain = develop_raw_to_photo(&input, &r, &opts).unwrap();
    r.luts = ["kodak-2383", "leica-mono"]
        .map(|id| alba_model::AdaptiveLutLayer {
            source: id.into(),
            enabled: true,
            strength: 1.,
            ..Default::default()
        })
        .to_vec();
    let a = develop_raw_to_photo(&input, &r, &opts).unwrap();
    assert_ne!(a.to_rgb8(), plain.to_rgb8());
    r.luts.reverse();
    let b = develop_raw_to_photo(&input, &r, &opts).unwrap();
    assert_ne!(a.to_rgb8(), b.to_rgb8());
    r.global.crop.right = 0.5;
    let preview = run_optical_lab_file(&input, &r, &Default::default(), None, None, false).unwrap();
    assert_eq!((preview.width, preview.height), (40, 48));
}

#[test]
fn local_nef_exif_and_edited_dimensions_when_available() {
    let path = std::env::var_os("ALBA_TEST_NEF")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../../scratch/alba_acceptance_run/raw_local/DSC_1583.NEF")
        });
    if !path.is_file() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let mut recipe = AlbaEditRecipe::default();
    recipe.global.crop.right = 0.5;
    let opts = DevelopOptions {
        prefer_gpu: false,
        max_long_edge: Some(192),
        ..Default::default()
    };
    let base = develop_raw_to_linear(&path, &AlbaEditRecipe::default(), &opts).unwrap();
    for (fmt, ext) in [("jpeg", "jpg"), ("exr", "exr"), ("ultrahdr", "jpg")] {
        let (out, w, h, _) = export_raw_pro(
            &path,
            &recipe,
            &dir.path().join(format!("sample.{ext}")),
            &opts,
            fmt,
            92,
            None,
        )
        .unwrap();
        assert_eq!((w, h), (base.width.div_ceil(2), base.height));
        if ext == "jpg" {
            let bytes = std::fs::read(out).unwrap();
            assert!(bytes.windows(5).any(|s| s == b"NIKON"));
            assert!(bytes.windows(5).any(|s| s == b"Alba "));
        }
    }
}

#[test]
fn malformed_program_is_reported_and_raw_base_has_no_user_gain() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let mut r = AlbaEditRecipe::default();
    let opts = DevelopOptions::default();
    let base = develop_raw_to_linear(&path, &r, &opts).unwrap();
    r.global.exposure_ev = 1.;
    let untouched = develop_raw_to_linear(&path, &r, &opts).unwrap();
    let edited = develop_raw_to_edited_linear(&path, &r, &opts).unwrap();
    assert_eq!(base.data, untouched.data);
    assert_eq!(edited.data[0], 2. * base.data[0]);
    for key in ["ai_program", "optical_lab"] {
        r.extra.insert(key.into(), json!("broken"));
        let err = develop_raw_to_photo(&path, &r, &opts).unwrap_err();
        assert!(err.to_string().contains(key));
        r.extra.remove(key);
    }
}

#[test]
fn proof_changes_with_saturation() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("color.png");
    image::RgbImage::from_pixel(32, 32, image::Rgb([200, 85, 45]))
        .save(&path)
        .unwrap();
    let mut recipe = AlbaEditRecipe::default();
    recipe.global.tone_mapper = ToneMapper::Neutral;
    recipe.global.saturation = -100.;
    let mono = soft_proof_file(&path, &recipe, "print", None).unwrap();
    recipe.global.saturation = 100.;
    let vivid = soft_proof_file(&path, &recipe, "print", None).unwrap();
    assert!(vivid.out_of_gamut_pixels > mono.out_of_gamut_pixels);
    assert_ne!(mono.warning_overlay_jpeg, vivid.warning_overlay_jpeg);
}

#[test]
fn sidecar_two_real_processes_keep_three_recipes() {
    if let Some(path) = std::env::var_os("ALBA_CHILD_RAW") {
        let id = std::env::var("ALBA_CHILD_BRANCH").unwrap();
        write_sidecar_atomic(
            Path::new(&path),
            &AlbaEditRecipe::new(AssetId::default(), RecipeId::new(id)),
        )
        .unwrap();
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let mut root = AlbaEditRecipe::new(AssetId::default(), RecipeId::new("root"));
    root.extra
        .insert("storyboard_steps".into(), json!("A".repeat(6_000_000)));
    write_sidecar_atomic(&path, &root).unwrap();
    let mut children = ["left", "right"].map(|id| {
        std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "integration_tests::sidecar_two_real_processes_keep_three_recipes",
            ])
            .env("ALBA_CHILD_RAW", &path)
            .env("ALBA_CHILD_BRANCH", id)
            .spawn()
            .unwrap()
    });
    let statuses = children.each_mut().map(|p| p.wait().unwrap());
    assert!(statuses.iter().all(|s| s.success()));
    let file = read_sidecar_file(&path).unwrap().unwrap();
    let mut ids: Vec<_> = file.recipes.iter().map(|r| r.recipe_id.as_str()).collect();
    ids.sort();
    assert_eq!(ids, ["left", "right", "root"]);
    assert_eq!(
        file.recipes[0].extra["storyboard_steps"]
            .as_str()
            .unwrap()
            .len(),
        6_000_000
    );
}

#[test]
fn linear_proxy_f16_preserves_highlights() {
    let mut image = alba_model::ImageF32::new(1, 1, alba_model::ColorDomain::LinearRec2020);
    image.data = vec![2., 1.5, -0.5];
    let bytes = alba_pro_export::exr_export::rgba16f_le(&image);
    assert_eq!(bytes, [0, 64, 0, 62, 0, 184, 0, 60]);
    if let Some(raw) = std::env::var_os("ALBA_TEST_NEF") {
        let p = develop_raw_to_linear_proxy_f16(Path::new(&raw), 720).unwrap();
        assert_eq!(p.width.max(p.height), 720);
        assert_eq!(p.rgba16f_le.len(), p.width as usize * p.height as usize * 8);
        assert!(
            p.rgba16f_le
                .as_chunks::<8>()
                .0
                .iter()
                .all(|v| v[6..] == [0, 60])
        );
        assert!(p.rgba16f_le.as_chunks::<8>().0.iter().any(|v| {
            v[..6]
                .as_chunks::<2>()
                .0
                .iter()
                .any(|c| (0x3c01..0x7c00).contains(&u16::from_le_bytes([c[0], c[1]])))
        }));
    }
}

#[test]
fn workflow_temperature_flat_and_v2_pixel_sha256() {
    let dir = tempfile::tempdir().unwrap();
    let path = std::env::var_os("ALBA_TEST_NEF")
        .map(PathBuf::from)
        .unwrap_or_else(|| fixture(dir.path()));
    for offset in [0, 60] {
        let global = if offset == 0 {
            json!({})
        } else {
            json!({"temp_kelvin":7600})
        };
        let hashes = [
            json!({"schema":"alba-flow/v1","recipe":{"tempOffset":offset}}),
            json!({"schema":"alba-flow/v2","recipe":{"global":global}}),
        ]
        .map(|v| {
            let p = dir.path().join("wb.json");
            std::fs::write(&p, serde_json::to_vec(&v).unwrap()).unwrap();
            let flow = AlbaWorkflow::load_file(&p).unwrap();
            assert_eq!(
                flow.recipe.global.temperature_k,
                (offset != 0).then_some(7600.)
            );
            let dev = develop_raw_to_photo(
                &path,
                &flow.recipe,
                &DevelopOptions {
                    max_long_edge: Some(256),
                    ..Default::default()
                },
            )
            .unwrap();
            alba_catalog::sha256_hex(&dev.to_rgb8())
        });
        eprintln!("offset={offset} {hashes:?}");
        assert_eq!(hashes[0], hashes[1]);
    }
}

#[test]
fn exr_avif_pq_ultrahdr_monochrome_decode() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("colored.png");
    image::RgbImage::from_pixel(64, 64, image::Rgb([222, 80, 31]))
        .save(&p)
        .unwrap();
    for (format, ext) in [("exr32", "exr"), ("avif-pq", "avif"), ("ultrahdr", "jpg")] {
        let pixels = [0., -100.].map(|sat| {
            let mut recipe = AlbaEditRecipe::default();
            recipe.global.saturation = sat;
            let dst = dir.path().join(format!("color{sat}.{ext}"));
            let (out, _, _, _) = export_raw_pro(
                &p,
                &recipe,
                &dst,
                &DevelopOptions::default(),
                format,
                98,
                None,
            )
            .unwrap();
            let bytes = std::fs::read(&out).unwrap();
            match ext {
                "exr" => {
                    alba_pro_export::exr_export::read_exr(&bytes, false)
                        .unwrap()
                        .0
                        .data
                }
                "avif" => {
                    let decoded = std::process::Command::new("magick")
                        .arg(&out)
                        .args(["-depth", "16", "-endian", "LSB", "rgb:-"])
                        .output()
                        .expect("AVIF 解码回归需要带 HEIF 支持的 ImageMagick");
                    assert!(
                        decoded.status.success(),
                        "{}",
                        String::from_utf8_lossy(&decoded.stderr)
                    );
                    decoded
                        .stdout
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|v| u16::from_le_bytes([v[0], v[1]]) as f32 / 65535.)
                        .collect()
                }
                _ => image::load_from_memory(&bytes)
                    .unwrap()
                    .into_rgb32f()
                    .into_raw(),
            }
        });
        assert_eq!(pixels[1].len(), 64 * 64 * 3);
        let delta = pixels[0]
            .iter()
            .zip(&pixels[1])
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / pixels[1].len() as f32;
        let chroma = pixels[1]
            .as_chunks::<3>()
            .0
            .iter()
            .map(|c| (c[0] - c[1]).abs().max((c[1] - c[2]).abs()))
            .fold(0., f32::max);
        eprintln!("{format} delta={delta} max_chroma={chroma}");
        assert!(delta > 0.01 && chroma <= 1e-3, "{format} {delta} {chroma}");
    }
}

#[test]
fn avif_exif_sdr_and_hdr() {
    let dir = tempfile::tempdir().unwrap();
    let path = std::env::var_os("ALBA_TEST_NEF")
        .map(PathBuf::from)
        .unwrap_or_else(|| fixture(dir.path()));
    for fmt in ["avif8", "avif-pq", "avif-hlg"] {
        let (out, _, _, _) = export_raw_pro(
            &path,
            &AlbaEditRecipe::default(),
            &dir.path().join(format!("{fmt}.avif")),
            &DevelopOptions::default(),
            fmt,
            85,
            Some(96),
        )
        .unwrap();
        let data = std::fs::read(out).unwrap();
        assert!(data.windows(4).any(|s| s == b"Exif"));
        assert!(data.windows(5).any(|s| s == b"Alba "));
        assert!(
            data.windows(10)
                .any(|s| s == [0x12, 1, 3, 0, 1, 0, 0, 0, 1, 0])
        );
        if is_raw_file(&path) {
            assert!(data.windows(5).any(|s| s == b"NIKON"));
            assert!(data.windows(4).any(|s| s == [3, 0x90, 2, 0]));
        }
    }
}

#[test]
fn canonical_cache_invalidates_and_marks_survive() {
    let dir = tempfile::tempdir().unwrap();
    let p = fixture(dir.path());
    let first = canonical_asset_id_cached(&p).unwrap();
    assert_eq!(
        first,
        AssetId::from_hash(blake3::hash(&std::fs::read(&p).unwrap()))
    );
    std::fs::write(&p, b"replacement").unwrap();
    let next = canonical_asset_id_cached(&p).unwrap();
    assert_ne!(first, next);
    let original_time = p.metadata().unwrap().modified().unwrap();
    std::fs::write(&p, b"REPLACEMENT").unwrap();
    std::fs::File::options()
        .write(true)
        .open(&p)
        .unwrap()
        .set_modified(original_time)
        .unwrap();
    assert_ne!(next, canonical_asset_id_cached(&p).unwrap());
    write_sidecar_rating_flag(&p, Some(5), Some(-1)).unwrap();
    write_sidecar_atomic(&p, &AlbaEditRecipe::default()).unwrap();
    let f = read_sidecar_file(&p).unwrap().unwrap();
    assert_eq!((f.rating, f.flag, f.recipes.len()), (5, -1, 1));
}
#[test]
fn proof_layers_and_watch_validation() {
    let dir = tempfile::tempdir().unwrap();
    let p = fixture(dir.path());
    let r = AlbaEditRecipe::default();
    let opt = OpticalLabConfig {
        film_enabled: true,
        film_preset: "portra400".into(),
        ..Default::default()
    };
    let ai = alba_ai_ops::AiProgram {
        rig: Some(alba_ai_ops::VirtualLightRig {
            lights: vec![alba_ai_ops::Light::DirectionalSun {
                direction: [0., 0., 1.],
                color: [0.8; 3],
            }],
            relief: 0.,
        }),
        ..Default::default()
    };
    let proof = |o, a| {
        compute_soft_proof_with_layers(&p, &r, o, a, SoftProofSpace::Srgb, 80)
            .unwrap()
            .proof_jpeg
    };
    let all = proof(Some(&opt), Some(&ai));
    assert_ne!(all, proof(None, Some(&ai)));
    assert_ne!(all, proof(Some(&opt), None));
    assert!(validate_watch_export_format("avif-pq").is_ok());
    assert!(validate_watch_export_format("unknown").is_err());
}
#[test]
fn embedded_icc_rgb_primaries() {
    use image::ImageEncoder;
    let dir = tempfile::tempdir().unwrap();
    let mut values = vec![];
    for domain in [
        alba_model::ColorDomain::Srgb,
        alba_model::ColorDomain::DisplayP3,
        alba_model::ColorDomain::AdobeRgb,
    ] {
        let path = dir.path().join(format!("{domain:?}.png"));
        let mut bytes = Vec::new();
        let mut enc = image::codecs::png::PngEncoder::new(&mut bytes);
        enc.set_icc_profile(alba_color::icc::profile(domain).unwrap().encode().unwrap())
            .unwrap();
        enc.write_image(&[200, 90, 35], 1, 1, image::ExtendedColorType::Rgb8)
            .unwrap();
        std::fs::write(&path, bytes).unwrap();
        let img = develop_raw_to_linear(&path, &Default::default(), &Default::default()).unwrap();
        values.push(img.data[0]);
    }
    assert!(
        values[1] > values[0] + 0.02 && values[2] > values[0] + 0.02,
        "{values:?}"
    );
}

#[test]
fn local_nef_film_and_capture_measurements() {
    let Some(raw) = std::env::var_os("ALBA_TEST_NEF") else {
        return;
    };
    let opts = DevelopOptions {
        max_long_edge: Some(960),
        ..Default::default()
    };
    let develop = |preset: Option<&str>| {
        let mut r = AlbaEditRecipe::default();
        if let Some(name) = preset {
            let lab = OpticalLabConfig {
                film_enabled: true,
                film_preset: name.into(),
                ..Default::default()
            };
            r.extra
                .insert("optical_lab".into(), serde_json::to_value(lab).unwrap());
        }
        develop_raw_to_photo(Path::new(&raw), &r, &opts).unwrap()
    };
    let base = develop(None);
    for film in [None, Some("portra400"), Some("cinestill800t")] {
        let photo = develop(film);
        let n = photo.image.data.len() as f64;
        let mean = photo.image.data.iter().map(|v| f64::from(*v)).sum::<f64>() / n;
        let delta = photo
            .image
            .data
            .iter()
            .zip(&base.image.data)
            .map(|(a, b)| f64::from((a - b).abs()))
            .sum::<f64>()
            / n;
        eprintln!(
            "film={film:?} DCP={:?} mean={mean:.6} abs_diff={delta:.6} clip={:?}",
            photo.dcp_profile_name, photo.clip_high_pct
        );
        if film.is_some() {
            assert!(delta > 0.002);
        }
    }
}

#[test]
fn foreign_sidecar_is_quarantined_and_null_clears_only_controlled_fields() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let other = dir.path().join("other.png");
    std::fs::write(&other, b"other").unwrap();
    for id in ["a", "b", "c"] {
        write_sidecar_atomic(
            &path,
            &AlbaEditRecipe::new(AssetId::default(), RecipeId::new(id)),
        )
        .unwrap();
    }
    let source = write_sidecar_rating_flag(&path, Some(5), None).unwrap();
    let sc = alba_catalog::sidecar_path_for(&other);
    std::fs::copy(&source, &sc).unwrap();
    let mut r = AlbaEditRecipe::new(canonical_asset_id(&other).unwrap(), RecipeId::new("new"));
    r.extra.insert("ai_program".into(), json!({"v":1}));
    r.extra.insert("vendor".into(), json!("keep"));
    write_sidecar_atomic(&other, &r).unwrap();
    let backup = other.with_extension(format!(
        "png.alba.orphaned.{}.json",
        &canonical_asset_id(&path).unwrap().as_str()[..8]
    ));
    assert_eq!(
        std::fs::read(backup).unwrap(),
        std::fs::read(&source).unwrap()
    );
    r.extra.clear();
    r.extra.insert("ai_program".into(), serde_json::Value::Null);
    write_sidecar_atomic(&other, &r).unwrap();
    let saved = read_sidecar_file(&other).unwrap().unwrap();
    assert_eq!(saved.rating, 0);
    assert_eq!(saved.recipes.len(), 1);
    assert_eq!(saved.recipes[0].asset_id, r.asset_id);
    assert!(!saved.recipes[0].extra.contains_key("ai_program"));
    assert_eq!(saved.recipes[0].extra["vendor"], "keep");
    std::fs::copy(&source, &sc).unwrap();
    write_sidecar_rating_flag(&other, Some(2), None).unwrap();
    let fresh = read_sidecar_file(&other).unwrap().unwrap();
    assert_eq!(fresh.rating, 2);
    assert!(fresh.recipes.is_empty());
}

#[test]
fn tint_migration_and_unknown_key_diagnostics() {
    let temp = tempfile::tempdir().unwrap();
    let path = std::env::var_os("ALBA_TEST_NEF")
        .map(PathBuf::from)
        .unwrap_or_else(|| fixture(temp.path()));
    let pixels = [
        json!({"tint":8,"unknown_slider":1}),
        json!({"global":{"tint":8}}),
    ]
    .map(|r| {
        let flow: AlbaWorkflow = serde_json::from_value(json!({"recipe":r})).unwrap();
        assert_eq!(flow.recipe.global.tint, Some(8.));
        let out = run_workflow_on_file(
            &flow,
            &path,
            &temp.path().join("test.jpg"),
            Some(320),
            false,
        )
        .unwrap();
        if r.get("unknown_slider").is_some() {
            assert!(out.diagnostics.iter().any(|s| s.contains("unknown_slider")));
        }
        image::open(out.output_path).unwrap().into_rgb8()
    });
    assert_eq!(pixels[0], pixels[1]);
}

#[test]
fn hdr_lut_extends_highlights_and_rejects_missing_resources() {
    let dir = tempfile::tempdir().unwrap();
    let p = fixture(dir.path());
    let mut r = AlbaEditRecipe::default();
    r.global.exposure_ev = 5.;
    r.luts.push(alba_model::AdaptiveLutLayer {
        enabled: true,
        strength: 1.,
        source: "leica-mono".into(),
        ..Default::default()
    });
    let img = develop_raw_to_edited_linear(&p, &r, &DevelopOptions::default()).unwrap();
    assert!(
        img.data
            .as_chunks::<3>()
            .0
            .iter()
            .all(|p| p[0] == p[1] && p[1] == p[2] && p[0] > 1.)
    );
    r.luts[0].source = "missing-asset".into();
    let err = develop_raw_to_edited_linear(&p, &r, &DevelopOptions::default()).unwrap_err();
    assert!(err.to_string().contains("找不到 LUT 资源：missing-asset"));
}

#[test]
fn canyon_reference_structure_and_personas() {
    use alba_ai_ops::{HeterogeneousStylePlanner, PhotoFingerprint, StyleArchetype};
    use alba_hypercompose::{CrossMaterialTransfer, MaterialTransferConfig, MaterialTransferMode};
    let Some(folder) = std::env::var_os("ALBA_CANYON_DIR") else {
        return;
    };
    let opts = DevelopOptions {
        max_long_edge: Some(1024),
        ..Default::default()
    };
    let load = |i| {
        develop_raw_to_linear(
            &Path::new(&folder).join(format!("DSC_{i}.NEF")),
            &Default::default(),
            &opts,
        )
        .unwrap()
    };
    let config = MaterialTransferConfig {
        mode: MaterialTransferMode::Combined,
        ..Default::default()
    };
    let planner = HeterogeneousStylePlanner {
        taste: Default::default(),
        diversity: 1.,
    };
    for (a, b) in [(1595, 1584), (1601, 1609)] {
        let target = load(a);
        let mut source = load(b);
        for img in [&target, &source] {
            let fp = PhotoFingerprint::extract(img).unwrap();
            let plan = planner.plan_single(0, &fp, &[]);
            eprintln!(
                "L={:.3} shadows={:.3} skin={:.3} style={}",
                fp.quantiles[1],
                fp.shadows,
                fp.skin_fraction,
                plan.archetype.label()
            );
            assert!(!matches!(
                plan.archetype,
                StyleArchetype::NightClarity | StyleArchetype::SoftPortrait
            ));
        }
        let transfer = |img: &alba_model::ImageF32| {
            CrossMaterialTransfer::transfer(&target, img, None, &config)
                .unwrap()
                .image
        };
        let output = transfer(&source);
        source.data.as_chunks_mut::<3>().0.reverse();
        let rotated = transfer(&source);
        let max = output
            .data
            .iter()
            .zip(rotated.data)
            .map(|(x, y)| (x - y).abs())
            .fold(0., f32::max);
        eprintln!("{a} <- {b} ref flip max={max}");
        assert!(max < 1e-5);
    }
}

#[test]
fn stale_e009_cannot_quarantine_or_replace_e010() {
    let tmp = tempfile::tempdir().unwrap();
    let raw = tmp.path().join("repeat.NEF");
    let replace = |name: &str| {
        if let Some(dir) = std::env::var_os("ALBA_W4_PAIR") {
            std::fs::copy(Path::new(&dir).join(format!("{name}.NEF")), &raw).unwrap();
        } else {
            std::fs::write(&raw, name).unwrap();
        }
        canonical_asset_id(&raw).unwrap()
    };
    let old = replace("E009");
    let mut r = AlbaEditRecipe::new(old.clone(), RecipeId::new("branch"));
    r.global.exposure_ev = 1.;
    let path = write_sidecar_recipe_checked(&raw, Some(&old), &r, true).unwrap();
    let mut child = r.clone();
    child.parent_recipe_id = Some(r.recipe_id.clone());
    child.recipe_id = RecipeId::new("unsaved");
    write_sidecar_recipe_checked(&raw, Some(&old), &child, false).unwrap();
    assert_eq!(
        read_sidecar_head_recipe(&raw).unwrap().recipe_id,
        r.recipe_id
    );
    let new = replace("E010");
    r.global.exposure_ev = 2.;
    let reject = || {
        let bytes = std::fs::read(&path).unwrap();
        let count = std::fs::read_dir(tmp.path()).unwrap().count();
        let err = write_sidecar_recipe_checked(&raw, Some(&old), &r, true).unwrap_err();
        assert!(matches!(err, alba_model::AlbaError::Invalid(_)));
        assert!(write_sidecar_rating_flag_checked(&raw, Some(&old), Some(5), None).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        assert_eq!(std::fs::read_dir(tmp.path()).unwrap().count(), count);
    };
    reject();
    let mut b = AlbaEditRecipe::new(new.clone(), RecipeId::new("branch"));
    b.global.exposure_ev = -1.;
    write_sidecar_recipe_checked(&raw, Some(&new), &b, true).unwrap();
    reject();
    let mut saved = read_sidecar_head_recipe(&raw).unwrap();
    assert_eq!(sidecar_branch_revision(&saved), 1);
    saved.extra.remove("_alba_write_guard");
    assert_eq!(saved, b);
}
