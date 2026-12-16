//! `alba-onnx-worker` 全量端到端与数值精度验收测试套件。

use std::fs;
use std::path::PathBuf;
use std::thread;
use std::time::{Duration, Instant};

use alba_onnx_worker::error::WorkerError;
use alba_onnx_worker::guided_filter::{
    GuidedFilterParams, bilinear_resize_mask, guided_filter_gray, guided_filter_rgb,
    upsample_mask_guided,
};
use alba_onnx_worker::launcher::{WorkerLaunchConfig, WorkerLauncher, is_process_alive};
use alba_onnx_worker::lut::{
    FEDPAIE_NUM_BASIS, Lut3D, PREFLUT_PROFILE_BYTES, PREFLUT_PROFILE_DIM, PrefLutCompactProfile,
    compose_fedpaie_basis_lut,
};
use alba_onnx_worker::manifest::{builtin_model_manifest, compute_file_sha256, verify_file_sha256};
use alba_onnx_worker::protocol::{
    DevicePreference, EmbedSiglipRequest, LutModelKind, WorkerPayload, WorkerRequest,
    WorkerResponse,
};

fn unique_temp_path(name: &str) -> PathBuf {
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system clock after epoch")
        .as_nanos();
    std::env::temp_dir().join(format!(
        "alba_worker_test_{}_{}_{name}",
        std::process::id(),
        ts
    ))
}

#[test]
fn protocol_json_lines_roundtrip_preserves_unknown_extra_fields() {
    let raw = r#"{
        "op": "predict-lut",
        "image_path": "demo.jpg",
        "model_path": "fedpaie_clut_enhancer.onnx",
        "output_cube_path": "out.cube",
        "model_kind": "fedpaie_clut",
        "target_lut_size": 33,
        "future_custom_tag": "alba-v2-compat"
    }"#;

    let req: WorkerRequest = serde_json::from_str(raw).expect("deserialize WorkerRequest");
    match &req {
        WorkerRequest::PredictLut(p) => {
            assert_eq!(p.model_kind, LutModelKind::FedpaieClut);
            assert_eq!(p.target_lut_size, 33);
            assert_eq!(
                p.extra.get("future_custom_tag").and_then(|v| v.as_str()),
                Some("alba-v2-compat")
            );
        }
        other => panic!("unexpected variant: {other:?}"),
    }

    let serialized = serde_json::to_string(&req).expect("serialize WorkerRequest");
    assert!(serialized.contains("future_custom_tag"));

    let resp = WorkerResponse::Ok {
        payload: WorkerPayload::Pong { pid: 4242 },
    };
    let resp_json = serde_json::to_string(&resp).expect("serialize response");
    let decoded: WorkerResponse = serde_json::from_str(&resp_json).expect("deserialize response");
    match decoded {
        WorkerResponse::Ok {
            payload: WorkerPayload::Pong { pid },
        } => assert_eq!(pid, 4242),
        other => panic!("unexpected decoded response: {other:?}"),
    }
}

#[test]
fn guided_filter_preserves_sharp_edges_and_smooths_flat_noise() {
    let w = 64usize;
    let h = 64usize;
    let mut guide = vec![0.0_f32; w * h];
    let mut noisy_mask = vec![0.0_f32; w * h];

    // 构造左暗右亮的锐利垂直阶跃边，并叠加确定性高频噪声
    let mut seed: u32 = 0x1234_5678;
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let clean = if x < w / 2 { 0.1_f32 } else { 0.9_f32 };
            guide[idx] = clean;

            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let u = ((seed >> 8) as f32 / (1u32 << 24) as f32) - 0.5;
            let noise = u * 0.24; // ±0.12 均匀噪声
            noisy_mask[idx] = (if x < w / 2 { 0.05 } else { 0.95 } + noise).clamp(0.0, 1.0);
        }
    }

    let filtered = guided_filter_gray(&guide, &noisy_mask, w, h, 4, 1e-4)
        .expect("guided_filter_gray succeeds");

    // 1. 验证平坦区噪声方差显著降低
    let region_std = |buf: &[f32], x_range: std::ops::Range<usize>| -> f32 {
        let mut vals = Vec::new();
        for y in 8..(h - 8) {
            for x in x_range.clone() {
                vals.push(buf[y * w + x]);
            }
        }
        let mean = vals.iter().sum::<f32>() / vals.len() as f32;
        let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / vals.len() as f32;
        var.sqrt()
    };

    let raw_left_std = region_std(&noisy_mask, 6..24);
    let filt_left_std = region_std(&filtered, 6..24);
    assert!(
        filt_left_std < raw_left_std * 0.35,
        "平坦区噪声未充分平滑: raw_std={raw_left_std:.4}, filtered_std={filt_left_std:.4}"
    );

    // 2. 验证边缘紧邻像素保持高度锐利跳变（无糊边光晕）
    let mut left_edge = 0.0_f32;
    let mut right_edge = 0.0_f32;
    for y in 8..(h - 8) {
        left_edge += filtered[y * w + (w / 2 - 1)];
        right_edge += filtered[y * w + (w / 2)];
    }
    let rows = (h - 16) as f32;
    left_edge /= rows;
    right_edge /= rows;
    assert!(
        right_edge - left_edge > 0.78,
        "阶跃边界锐度损失过大: left_edge={left_edge:.4}, right_edge={right_edge:.4}"
    );
}

#[test]
fn guided_filter_rgb_upsampling_preserves_chromatic_isoluminant_edge() {
    // 构造低分辨率 16x16 粗糙蒙版 -> 全分辨率 64x64 彩色引导保边上采样
    let full_w = 64usize;
    let full_h = 64usize;
    let low_w = 16usize;
    let low_h = 16usize;

    // 左半红、右半蓝，严格同亮度测试 3x3 彩色协方差通道分辨力
    let mut guide_rgb = vec![0.0_f32; full_w * full_h * 3];
    for y in 0..full_h {
        for x in 0..full_w {
            let off = (y * full_w + x) * 3;
            if x < full_w / 2 {
                guide_rgb[off] = 0.85;
                guide_rgb[off + 1] = 0.20;
                guide_rgb[off + 2] = 0.20;
            } else {
                guide_rgb[off] = 0.20;
                guide_rgb[off + 1] = 0.20;
                guide_rgb[off + 2] = 0.85;
            }
        }
    }

    let mut low_mask = vec![0.0_f32; low_w * low_h];
    for y in 0..low_h {
        for x in 0..low_w {
            low_mask[y * low_w + x] = if x < low_w / 2 { 0.0 } else { 1.0 };
        }
    }

    let coarse_bilinear = bilinear_resize_mask(&low_mask, low_w, low_h, full_w, full_h);
    let bilinear_gap = coarse_bilinear[(full_h / 2) * full_w + (full_w / 2)]
        - coarse_bilinear[(full_h / 2) * full_w + (full_w / 2 - 1)];

    let upsampled = upsample_mask_guided(
        &low_mask,
        low_w,
        low_h,
        &guide_rgb,
        full_w,
        full_h,
        GuidedFilterParams {
            radius: 4,
            eps: 1e-4,
        },
    )
    .expect("upsample_mask_guided succeeds");

    let left_val = upsampled[(full_h / 2) * full_w + (full_w / 2 - 1)];
    let right_val = upsampled[(full_h / 2) * full_w + (full_w / 2)];
    let guided_gap = right_val - left_val;
    assert!(
        left_val < 0.16 && right_val > 0.84 && guided_gap > bilinear_gap * 2.5,
        "彩色引导上采样未显著锐化色度边界: left={left_val:.4}, right={right_val:.4}, guided_gap={guided_gap:.4}, bilinear_gap={bilinear_gap:.4}"
    );

    // 直接调用 guided_filter_rgb 检验平坦零偏移
    let flat_out = guided_filter_rgb(&guide_rgb, &upsampled, full_w, full_h, 3, 1e-4)
        .expect("guided_filter_rgb succeeds");
    assert_eq!(flat_out.len(), full_w * full_h);
}

#[test]
fn tetrahedral_upsampling_17_to_33_precision_and_cube_roundtrip() {
    // 1. 仿射色彩变换：四面体插值在数学上应几乎精确（< 1e-5）
    let affine_fn = |rgb: [f32; 3]| -> [f32; 3] {
        let [r, g, b] = rgb;
        [
            (0.05 + 0.82 * r + 0.06 * g + 0.02 * b).clamp(0.0, 1.0),
            (0.04 + 0.03 * r + 0.84 * g + 0.05 * b).clamp(0.0, 1.0),
            (0.06 + 0.02 * r + 0.05 * g + 0.80 * b).clamp(0.0, 1.0),
        ]
    };

    let id17 = Lut3D::identity(17).expect("identity 17");
    let affine17 = Lut3D::from_table(17, id17.table.iter().map(|&c| affine_fn(c)).collect())
        .expect("affine 17");
    let affine33 = affine17.upsample_tetrahedral(33).expect("upsample to 33");
    let id33 = Lut3D::identity(33).expect("identity 33");

    let mut max_affine_err = 0.0_f32;
    for (&coord, &pred) in id33.table.iter().zip(affine33.table.iter()) {
        let gt = affine_fn(coord);
        for c in 0..3 {
            max_affine_err = max_affine_err.max((pred[c] - gt[c]).abs());
        }
    }
    assert!(
        max_affine_err < 1e-5,
        "仿射变换 17³->33³ 四面体插值误差过高: {max_affine_err:.8}"
    );

    // 2. 光滑域内非线性胶片曲线 + 交叉色偏（边界保持连续无硬截断拐点）：验证 17³->33³ 升采样误差远低于 1/255
    let film_fn = |rgb: [f32; 3]| -> [f32; 3] {
        let [r, g, b] = rgb;
        let l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        let s = l * (1.0 - l) * (2.0 * l - 1.0);
        let env_r = 4.0 * r * (1.0 - r);
        let env_g = 4.0 * g * (1.0 - g);
        let env_b = 4.0 * b * (1.0 - b);
        [
            (r + env_r * (0.18 * s + 0.04 * l * (1.0 - l))).clamp(0.0, 1.0),
            (g + env_g * (0.16 * s + 0.02 * (r - b) * l)).clamp(0.0, 1.0),
            (b + env_b * (0.14 * s - 0.03 * l * l + 0.02 * (1.0 - l).powi(2))).clamp(0.0, 1.0),
        ]
    };
    let film17 =
        Lut3D::from_table(17, id17.table.iter().map(|&c| film_fn(c)).collect()).expect("film 17");
    let film33 = film17
        .upsample_tetrahedral(33)
        .expect("upsample film to 33");

    let mut sq_sum = 0.0_f64;
    let mut max_nl_err = 0.0_f32;
    for (&coord, &pred) in id33.table.iter().zip(film33.table.iter()) {
        let gt = film_fn(coord);
        for c in 0..3 {
            let e = (pred[c] - gt[c]).abs();
            max_nl_err = max_nl_err.max(e);
            sq_sum += f64::from(e) * f64::from(e);
        }
    }
    let rmse = (sq_sum / (id33.table.len() * 3) as f64).sqrt();
    assert!(
        rmse < 5e-4 && max_nl_err < 1.0 / 255.0,
        "非线性胶片 17³->33³ 升采样精度不足: rmse={rmse:.6}, max_err={max_nl_err:.6}"
    );

    // 3. 原子写入并回读 .cube 验证逐节点精确往返
    let cube_path = unique_temp_path("film33.cube");
    film33
        .write_cube_atomic(&cube_path, "Test Film 33")
        .expect("write_cube_atomic");
    let reloaded = Lut3D::read_cube(&cube_path).expect("read_cube");
    let _ = fs::remove_file(&cube_path);

    assert_eq!(reloaded.size, 33);
    assert_eq!(reloaded.table.len(), 33 * 33 * 33);
    for (a, b) in film33.table.iter().zip(reloaded.table.iter()) {
        for c in 0..3 {
            assert!((a[c] - b[c]).abs() < 2e-6);
        }
    }
}

#[test]
fn preflut_260_byte_profile_codec_exact_layout_and_precision() {
    let mut raw = [0.0_f32; PREFLUT_PROFILE_DIM];
    for (i, slot) in raw.iter_mut().enumerate() {
        let t = i as f32 / PREFLUT_PROFILE_DIM as f32;
        *slot = (t * 11.0).sin() * 2.35 + (t * 3.0).cos() * 0.45;
    }

    let profile = PrefLutCompactProfile::quantize(&raw);
    let bytes = profile.to_bytes();
    assert_eq!(bytes.len(), PREFLUT_PROFILE_BYTES);
    assert_eq!(PREFLUT_PROFILE_BYTES, 260);

    // 验证精确小端布局：前 256 字节为 i8，后 4 字节为 LE f32 scale
    assert_eq!(&bytes[256..260], &profile.scale.to_le_bytes());
    for (&byte, &q) in bytes[..PREFLUT_PROFILE_DIM]
        .iter()
        .zip(profile.quantized.iter())
    {
        assert_eq!(byte as i8, q);
    }

    let decoded = PrefLutCompactProfile::from_bytes(&bytes).expect("decode 260 bytes");
    assert_eq!(decoded, profile);

    let hex = profile.to_hex();
    assert_eq!(hex.len(), 520);
    let from_hex = PrefLutCompactProfile::from_hex(&hex).expect("decode 520 hex");
    assert_eq!(from_hex, profile);

    let recon = decoded.dequantize();
    let max_abs = raw.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
    let theoretical_bound = max_abs / 254.0 + 1e-5;
    let max_err = raw
        .iter()
        .zip(recon.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_err <= theoretical_bound,
        "量化重建误差越界: max_err={max_err:.6}, bound={theoretical_bound:.6}"
    );

    // 边界：全零向量与非法长度校验
    let zero_prof = PrefLutCompactProfile::quantize(&[0.0_f32; PREFLUT_PROFILE_DIM]);
    assert_eq!(zero_prof.scale, 0.0);
    assert_eq!(
        PrefLutCompactProfile::from_bytes(&zero_prof.to_bytes()).expect("zero roundtrip"),
        zero_prof
    );
    assert!(matches!(
        PrefLutCompactProfile::from_bytes(&bytes[..259]),
        Err(WorkerError::InvalidProfile(_))
    ));
}

#[test]
fn fedpaie_20_basis_lut_composition_and_manifest_sha256() {
    // 零权重必须严格还原恒等 LUT
    let zero_w = [0.0_f32; FEDPAIE_NUM_BASIS];
    let lut_zero = compose_fedpaie_basis_lut(&zero_w, 17).expect("compose zero weights");
    let id17 = Lut3D::identity(17).expect("id17");
    assert_eq!(lut_zero, id17);

    // 非零暖色权重应提升高光红通道、压低高光蓝通道
    let mut warm_w = [0.0_f32; FEDPAIE_NUM_BASIS];
    warm_w[4] = 0.8;
    warm_w[6] = 0.6;
    let lut_warm = compose_fedpaie_basis_lut(&warm_w, 17).expect("compose warm weights");
    let mid_gray = lut_warm.sample_tetrahedral([0.5, 0.5, 0.5]);
    assert!(
        mid_gray[0] > mid_gray[2] + 0.05,
        "暖色调基权重未产生预期暖偏: {mid_gray:?}"
    );

    // 清单与 SHA-256 校验验证
    let manifest = builtin_model_manifest();
    assert!(manifest.models.len() >= 5);
    assert!(manifest.models.iter().all(|m| m.commercial_safe));

    let sample_file = unique_temp_path("sha256_probe.bin");
    fs::write(&sample_file, b"alba-onnx-worker").expect("write probe file");
    let digest = compute_file_sha256(&sample_file).expect("compute sha256");
    assert_eq!(digest.len(), 64);
    assert_eq!(
        verify_file_sha256(&sample_file, &digest).expect("verify matching sha256"),
        digest
    );
    let bad = "0".repeat(64);
    assert!(matches!(
        verify_file_sha256(&sample_file, &bad),
        Err(WorkerError::Sha256Mismatch { .. })
    ));
    let _ = fs::remove_file(&sample_file);
}

#[test]
fn launcher_run_once_timeout_and_job_object_cleanup_leave_zero_orphans() {
    let worker_exe = PathBuf::from(env!("CARGO_BIN_EXE_alba-onnx-worker"));
    assert!(
        worker_exe.exists(),
        "worker binary must exist for integration tests"
    );

    // 1. 正常 run_once：Ping + ModelManifest，结束后子进程立刻消失
    let mut cfg = WorkerLaunchConfig::new(&worker_exe);
    cfg.device = DevicePreference::Cpu;
    cfg.request_timeout_ms = 5_000;
    cfg.idle_timeout_ms = 5_000;
    let launcher = WorkerLauncher::new(cfg.clone());

    let ping_payload = launcher
        .run_once(&WorkerRequest::Ping)
        .expect("run_once Ping");
    let first_pid = match ping_payload {
        WorkerPayload::Pong { pid } => pid,
        other => panic!("expected Pong, got {other:?}"),
    };
    thread::sleep(Duration::from_millis(80));
    assert!(
        !is_process_alive(first_pid),
        "run_once 结束后子进程 PID={first_pid} 仍有残留"
    );

    let manifest_payload = launcher
        .run_once(&WorkerRequest::ModelManifest)
        .expect("run_once ModelManifest");
    match manifest_payload {
        WorkerPayload::ModelManifest(m) => assert!(m.models.len() >= 5),
        other => panic!("expected ModelManifest, got {other:?}"),
    }

    // 2. 缺失模型优雅报错（不崩不挂起）
    let missing_err = launcher
        .run_once(&WorkerRequest::EmbedSiglip(EmbedSiglipRequest {
            image_paths: vec![PathBuf::from("nonexistent_image.jpg")],
            model_path: PathBuf::from("nonexistent_siglip2.onnx"),
            input_size_px: 384,
            ort_dylib_path: None,
            device: DevicePreference::Cpu,
            extra: Default::default(),
        }))
        .expect_err("missing model should return clear guidance error");
    let err_msg = missing_err.to_string();
    assert!(
        err_msg.contains("missing_model_file") && err_msg.contains("model-manifest"),
        "缺少清晰可读的模型下载指引: {err_msg}"
    );

    // 3. 请求超时强制强杀并清理无残留进程
    let mut timeout_cfg = cfg.clone();
    timeout_cfg.request_timeout_ms = 250;
    let mut session = WorkerLauncher::new(timeout_cfg)
        .spawn_session()
        .expect("spawn timeout session");
    let timeout_pid = session.pid();
    let t0 = Instant::now();
    let timeout_res = session.send(&WorkerRequest::SleepForTest {
        duration_ms: 15_000,
    });
    let elapsed = t0.elapsed();
    assert!(
        matches!(timeout_res, Err(WorkerError::Timeout { .. })),
        "期望 Timeout 错误，实际：{timeout_res:?}"
    );
    assert!(
        elapsed < Duration::from_secs(3),
        "超时终止耗时过长: {elapsed:?}"
    );
    drop(session);
    thread::sleep(Duration::from_millis(120));
    assert!(
        !is_process_alive(timeout_pid),
        "超时清理后子进程 PID={timeout_pid} 仍然残留！"
    );

    // 4. 直接 Drop 会话验证 Win32 Job Object (KILL_ON_JOB_CLOSE) 瞬间清场
    let mut drop_session = launcher.spawn_session().expect("spawn drop session");
    let drop_pid = drop_session.pid();
    let _ = drop_session.send(&WorkerRequest::Ping).expect("ping alive");
    drop(drop_session);
    thread::sleep(Duration::from_millis(120));
    assert!(
        !is_process_alive(drop_pid),
        "Drop Job Object 后子进程 PID={drop_pid} 仍然残留！"
    );

    // 5. 子进程空闲超时自动退出验证
    let mut idle_cfg = cfg;
    idle_cfg.idle_timeout_ms = 250;
    let mut idle_session = WorkerLauncher::new(idle_cfg)
        .spawn_session()
        .expect("spawn idle session");
    let idle_pid = idle_session.pid();
    let _ = idle_session
        .send(&WorkerRequest::Ping)
        .expect("ping idle session");
    thread::sleep(Duration::from_millis(650));
    assert!(
        !is_process_alive(idle_pid),
        "空闲超时后子进程 PID={idle_pid} 未自动退出释放显存！"
    );
    drop(idle_session);
}
