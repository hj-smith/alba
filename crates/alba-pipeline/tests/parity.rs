use alba_color::{icc, lut::Cube};
use alba_model::{ColorDomain, GlobalWhiteboxParams, GradeWheel, ToneMapper};
use alba_pipeline::{
    finish::Finish,
    gpu_exec::{Engine, Gpu},
};
use glam::{Vec3, vec3};
use std::time::Instant;
#[test]
fn raw_to_display() {
    use alba_color::geometry::{GainMap, Opcode, WarpRectilinear};
    use alba_model::{RawInfo, SensorFrame, SensorLayout};
    use alba_pipeline::raw_gpu::RawGpu;
    use glam::vec2;
    let gpu = Gpu::new().unwrap();
    let raw = RawGpu::new(&gpu).unwrap();
    let (w, h) = (257, 129);
    let gain = || {
        Opcode::Gain(GainMap {
            area: [0, 0, h, w],
            plane: 0,
            planes: 3,
            pitch: [1, 1],
            width: 2,
            height: 2,
            spacing: vec2(1., 1.),
            origin: vec2(0., 0.),
            channels: 1,
            gains: vec![1.2, 1.03, 1.01, 1.1],
        })
    };
    let ops = [
        gain(),
        Opcode::Warp(WarpRectilinear {
            center: vec2(0.49, 0.51),
            coefficients: vec![[1., -0.116, 0.03, -0.005, 0.002, -0.001]; 3],
        }),
        gain(),
    ];
    for (index, colors) in [
        [0, 1, 1, 2],
        [1, 2, 0, 1],
        [2, 1, 1, 0],
        [1, 0, 2, 1],
        [0, 1, 1, 2],
        [0, 1, 1, 2],
    ]
    .into_iter()
    .enumerate()
    {
        let info = RawInfo {
            width: w,
            height: h,
            layout: SensorLayout::Cfa {
                width: 2,
                height: 2,
                colors: colors.into(),
            },
            black_level: [512., 508., 510., 507.],
            white_level: [15500.; 4],
            forward_matrix_1: Some([0.6, 0.2, 0.16422, 0.3, 0.63, 0.07, 0.01, 0.1, 0.71521]),
            ..Default::default()
        };
        let data = (0..w * h)
            .map(|i| {
                let x = i % w;
                let y = i / w;
                let c = colors[(x % 2 + 2 * (y % 2)) as usize];
                if index == 5 {
                    // 同一条斜山脊两侧分别覆盖亮蓝天、天光阴影和黄绿纹理。
                    let pixel = if y < 36 + x / 5 {
                        [0.12, 0.22, 0.46]
                    } else if x < 128 {
                        [0.026, 0.033, 0.052]
                    } else {
                        [0.18 + 0.05 * (x as f32 * 0.1).sin(), 0.19, 0.09]
                    };
                    return (510. + 14990. * pixel[c as usize] + ((x + 7 * y) % 23) as f32) as u16;
                }
                let l = (x as f32 / 256.).powf(2.) * 1.72 + 0.012 * (y as f32 * 0.4).sin();
                (510. + 14990. * l * [1., 0.6, 0.39][c as usize]).clamp(0., 15500.) as u16
            })
            .collect();
        let mut info = info;
        if index == 1 || index == 5 {
            info.extra
                .insert("dcp_baseline_exposure_ev".into(), serde_json::json!(0.45));
            info.extra.insert(
                "dcp_tone_curve".into(),
                serde_json::json!([[0., 0.], [0.18, 0.24], [0.71, 0.82], [1., 1.]]),
            );
        }
        if index == 5 {
            info.extra
                .insert("dcp_camera_render".into(), serde_json::json!(true));
        }
        if index >= 4 {
            info.model = "NIKON Z 7_2".into();
            info.lens = Some("NIKKOR Z 24-120mm f/4 S".into());
            info.focal_length_mm = Some(24.);
            info.f_number = Some(4.);
            info.extra.insert("dcp_look".into(),serde_json::json!({"dims":[2,2,2],"srgb":true,"data":[[0,1,1],[2,1.1,1],[0,1,1],[-2,1,1],[0,1,1],[4,1.1,1],[0,1,1],[-4,1,1]]}));
            info.extra
                .insert("capture_compensation_ev".into(), serde_json::json!(0.36));
        }
        let frame = SensorFrame { info, data };
        let mut g = params();
        if index >= 4 {
            g.lens_correction = true;
        }
        g.highlight_reconstruction = index != 3;
        let ops = if index >= 4 { &[][..] } else { &ops[..] };
        let neutral = vec3(0.78, 1., 0.65);
        for half in [false, true] {
            let cpu = alba_pipeline::develop(&frame, &g, 5400., neutral, ops, half).unwrap();
            let input: Vec<_> = cpu.iter().map(|v| v.extend(1.).to_array()).collect();
            let expected = Finish::new(&g).cpu(&input);
            let buf = raw.develop(&frame, &g, 5400., neutral, ops, half).unwrap();
            let mut stage = gpu.cache_buffer(&buf, None, None).unwrap();
            stage.dispatch(&g, Vec3::ONE, 1.).unwrap();
            let out = stage.read().unwrap();
            print!("raw {index} half={half} ");
            compare(&expected, &out, false);
            if index == 5 {
                gpu.render_rgba8(&buf, None, &g, 1., |packed| {
                    assert_eq!(packed.len(), out.len());
                    for (pixel, rgb) in packed.iter().zip(&out) {
                        assert_eq!(*pixel, rgb.map(|x| (x * 255. + 0.5) as u8));
                    }
                })
                .unwrap();
            }
        }
    }
}
fn raw_timings() {
    use alba_color::geometry::{Opcode, WarpRectilinear};
    use alba_model::{RawInfo, SensorFrame};
    use alba_pipeline::raw_gpu::RawGpu;
    let gpu = Gpu::new().unwrap();
    let raw = RawGpu::new(&gpu).unwrap();
    let (w, h) = (3840, 2160);
    let info = RawInfo {
        width: w,
        height: h,
        black_level: [512.; 4],
        white_level: [15500.; 4],
        forward_matrix_1: Some([0.6, 0.2, 0.16422, 0.3, 0.63, 0.07, 0.01, 0.1, 0.71521]),
        ..Default::default()
    };
    let frame = SensorFrame {
        info,
        data: (0..w * h)
            .map(|i| {
                let col = (i % 2 + 2 * (i / w % 2)) as usize;
                let x = (i % w) / 2;
                (512 + x * [12, 7, 7, 5][col]).min(15500) as u16
            })
            .collect(),
    };
    let g = params();
    let ops = [Opcode::Warp(WarpRectilinear {
        center: glam::Vec2::splat(0.5),
        coefficients: vec![[1., -0.116, 0.03, -0.005, 0.002, -0.001]],
    })];
    for half in [true, false] {
        let mut ms = vec![];
        for i in 0..23 {
            let start = Instant::now();
            let buf = raw
                .develop(&frame, &g, 5400., vec3(0.78, 1., 0.65), &ops, half)
                .unwrap();
            gpu.wait().unwrap();
            if i >= 3 {
                ms.push(start.elapsed().as_secs_f64() * 1000.)
            }
            std::hint::black_box(buf);
        }
        ms.sort_by(f64::total_cmp);
        println!(
            "CFA 3840x2160 -> half={half} ms median={:.4} p95={:.4}",
            (ms[9] + ms[10]) / 2.,
            ms[18]
        );
    }
}
fn chart(n: usize) -> Vec<[f32; 4]> {
    (0..n)
        .map(|i| {
            let t = (i % 1024) as f32 / 1023.;
            let u = ((i / 1024) % 64) as f32 / 63.;
            let v = match i / 1024 % 8 {
                0 => Vec3::splat(t * 4. - 0.05),
                1 => vec3(t * 12., u, 0.02),
                2 => vec3(-0.01, u * t * 3., 1. - t),
                3 => vec3(t * t, u, 8. * t),
                4 => vec3(t - 0.5, u - 0.5, t * u - 0.25) * 0.05,
                5 => Vec3::splat(2f32.powf(22. * t - 16.)),
                6 => vec3(t, 1. - t, u),
                _ => vec3(0.99 * t, 1.01 * t, t) * u,
            };
            v.extend(1.).to_array()
        })
        .collect()
}
fn params() -> GlobalWhiteboxParams {
    let mut g = GlobalWhiteboxParams {
        exposure_ev: 0.63,
        contrast: 21.,
        highlights: -42.,
        shadows: 31.,
        whites: 9.,
        blacks: -3.,
        vibrance: 19.,
        saturation: 7.,
        ..Default::default()
    };
    g.tone_curve.luma = vec![[0., 0.], [0.23, 0.26], [0.55, 0.51], [1., 1.]];
    g.tone_curve.red = vec![[0., 0.], [0.5, 0.49], [1., 1.]];
    g.tone_curve.green = vec![[0.2, 0.21], [0.7, 0.65]];
    g.tone_curve.blue = vec![[0., 0.], [0.3, 0.32], [1., 1.]];
    for (k, b) in g.hsl.iter_mut().enumerate() {
        b.hue_shift_deg = k as f32 * 5. - 15.;
        b.chroma = 27. - k as f32 * 6.;
        b.lightness = 6. - k as f32 * 3.;
    }
    let wheel = |hue_deg| GradeWheel {
        hue_deg,
        chroma: 8.,
        luminance: 2.,
        ..Default::default()
    };
    g.color_grading.shadows = wheel(230.);
    g.color_grading.midtones = wheel(80.);
    g.color_grading.highlights = wheel(45.);
    g.color_grading.global = wheel(320.);
    g
}
fn look() -> Cube {
    let mut c = Cube::identity(33);
    for v in &mut c.values {
        *v = vec3(
            v.x * 0.93 + 0.07 * v.y,
            v.y.powf(0.87),
            v.z * (1. - v.x * 0.09),
        )
    }
    c
}
// 独立于引擎的 CIELAB D65 / CIEDE2000 复核，P3 与 sRGB 共用传递函数。
fn cielab(pixel: [f32; 4], p3: bool) -> [f64; 3] {
    let [r, g, b, _] = pixel.map(|v| {
        let x = f64::from(v);
        if x <= 0.04045 {
            x / 12.92
        } else {
            ((x + 0.055) / 1.055).powf(2.4)
        }
    });
    let [x, y, z] = if p3 {
        [
            0.48657095 * r + 0.26566769 * g + 0.19821729 * b,
            0.22897456 * r + 0.69173852 * g + 0.07928691 * b,
            0.04511338 * g + 1.04394437 * b,
        ]
    } else {
        [
            0.4123908 * r + 0.35758434 * g + 0.18048079 * b,
            0.212639 * r + 0.71516868 * g + 0.07219232 * b,
            0.01933082 * r + 0.11919478 * g + 0.95053215 * b,
        ]
    };
    let [x, y, z] = [x / 0.95045593, y, z / 1.08905775].map(|x| {
        if x > 216. / 24389. {
            x.cbrt()
        } else {
            (24389. / 27. * x + 16.) / 116.
        }
    });
    [116. * y - 16., 500. * (x - y), 200. * (y - z)]
}
fn de00([l, a, b]: [f64; 3], [m, c, d]: [f64; 3]) -> f64 {
    let ratio = |v: f64| (v.powi(7) / (v.powi(7) + 25f64.powi(7))).sqrt();
    let g = 1. + 0.5 * (1. - ratio((a.hypot(b) + c.hypot(d)) * 0.5));
    let polar = |a: f64, b: f64| {
        (
            (a * g).hypot(b),
            b.atan2(a * g).to_degrees().rem_euclid(360.),
        )
    };
    let (c1, h1) = polar(a, b);
    let (c2, h2) = polar(c, d);
    let avg = (c1 + c2) / 2.;
    let dl = (l + m) / 2. - 50.;
    let mut dh = h2 - h1;
    let mut h = (h1 + h2) / 2.;
    if c1 * c2 == 0. {
        dh = 0.;
        h *= 2.
    } else if dh.abs() > 180. {
        dh -= 360. * dh.signum();
        h += if h < 180. { 180. } else { -180. };
    }
    let cos = |a: f64| a.to_radians().cos();
    let t = 1. - 0.17 * cos(h - 30.) + 0.24 * cos(2. * h) + 0.32 * cos(3. * h + 6.)
        - 0.2 * cos(4. * h - 63.);
    let rt = -2.
        * ratio(avg)
        * (60. * (-((h - 275.) / 25.).powi(2)).exp())
            .to_radians()
            .sin();
    let vl = (m - l) / (1. + 0.015 * dl * dl / (20. + dl * dl).sqrt());
    let vc = (c2 - c1) / (1. + 0.045 * avg);
    let vh = 2. * (c1 * c2).sqrt() * (dh / 2.).to_radians().sin() / (1. + 0.015 * avg * t);
    (vl * vl + vc * vc + vh * vh + rt * vc * vh).sqrt()
}
#[test]
fn standard_pair() {
    let d = de00([50., 2.6772, -79.7751], [50., 0., -82.7485]);
    assert!((d - 2.0425).abs() < 0.00005);
}
fn compare(a: &[[f32; 4]], b: &[[f32; 4]], p3: bool) {
    let max_de = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| de00(cielab(x, p3), cielab(y, p3)))
        .fold(0f64, f64::max);
    print!("dE00={max_de:.7} ");
    assert!(max_de <= 0.5);
    assert_eq!(a.len(), b.len());
    let mut d = Vec::with_capacity(a.len() * 3);
    for (p, q) in a.iter().zip(b) {
        for k in 0..3 {
            let diff = (p[k] - q[k]).abs();
            assert!(diff.is_finite());
            d.push(diff)
        }
    }
    d.sort_unstable_by(f32::total_cmp);
    let p = d[(999 * d.len()).div_ceil(1000) - 1];
    let max = d[d.len() - 1];
    println!(
        "channels={} p999={p:.9} max={max:.9} over={}",
        d.len(),
        d.iter().filter(|&&x| x > 1. / 255.).count()
    );
    assert!(p <= 1. / 255. && max <= 1. / 255.);
}
#[test]
fn all_pixels() {
    let gpu = Gpu::new().unwrap();
    let input = chart(65539);
    let mut g = params();
    let mut table = look();
    let display = icc::display_lut(
        &icc::profile(ColorDomain::DisplayP3)
            .unwrap()
            .encode()
            .unwrap(),
    )
    .unwrap();
    for i in 0..6 {
        let neutral = GlobalWhiteboxParams::default();
        g.tone_mapper = if i % 2 == 0 {
            ToneMapper::Sigmoid
        } else {
            ToneMapper::Agx
        };
        table.domain = match i {
            3 => ColorDomain::AdobeRgb,
            4 | 5 => ColorDomain::Rec709,
            _ => ColorDomain::Srgb,
        };
        table.gamma24 = i == 5;
        let mut f = Finish::new(if i == 0 { &neutral } else { &g });
        if i > 0 {
            f.balance = vec3(1.1, 1., 0.86);
            f.look = Some(&table);
            f.strength = 0.73
        }
        if i == 2 || i == 3 {
            f.display = Some(&display)
        }
        let mut c = gpu.cache(&input, f.look, f.display).unwrap();
        c.dispatch(f.global, f.balance, f.strength).unwrap();
        let out = c.read().unwrap();
        let cpu = f.cpu(&input);
        print!("case {i} {:?} {:?} ", f.global.tone_mapper, table.domain);
        compare(&cpu, &out, f.display.is_some());
        let mut fallback = Engine {
            gpu: None,
            fallback: Some("测试".into()),
        };
        assert_eq!(fallback.render(&f, &input), cpu);
    }
}
#[test]
#[ignore = "手动独占计时"]
fn timings() {
    raw_timings();
    let gpu = Gpu::new().unwrap();
    let mut g = params();
    let table = look();
    let display = icc::display_lut(
        &icc::profile(ColorDomain::DisplayP3)
            .unwrap()
            .encode()
            .unwrap(),
    )
    .unwrap();
    for (w, h) in [(1920, 1080), (3840, 2160)] {
        let input = chart(w * h);
        let mut c = gpu.cache(&input, Some(&table), Some(&display)).unwrap();
        let mut ms = vec![];
        let mut read = vec![];
        for i in 0..110 {
            g.exposure_ev = i as f32 * 0.01;
            let t = Instant::now();
            c.dispatch(&g, Vec3::ONE, 0.73).unwrap();
            gpu.wait().unwrap();
            let d = t.elapsed().as_secs_f64() * 1000.;
            if i >= 10 {
                ms.push(d)
            }
            if i >= 100 {
                let rgb = c.read().unwrap();
                read.push(t.elapsed().as_secs_f64() * 1000.);
                std::hint::black_box(rgb);
            }
        }
        ms.sort_by(f64::total_cmp);
        read.sort_by(f64::total_cmp);
        let f = Finish {
            global: &g,
            balance: Vec3::ONE,
            look: Some(&table),
            display: Some(&display),
            strength: 0.73,
        };
        let t = Instant::now();
        let cpu = f.cpu(&input);
        let dt = t.elapsed().as_secs_f64() * 1000.;
        std::hint::black_box(cpu);
        println!(
            "{w}x{h} ms median={:.4} p95={:.4} with_read_median={:.4} cpu={dt:.4}",
            (ms[49] + ms[50]) / 2.,
            ms[94],
            (read[4] + read[5]) / 2.
        );
    }
}

/// 将画布的实际函数挂到测试计算入口，绕开显示器色管和 8 位交换链。
#[test]
fn canvas_cpu_dx12() {
    use wgpu::{BufferUsages as Usage, util::DeviceExt};
    let gpu = Gpu::new().unwrap();
    let dev = &gpu.device;
    let source = concat!(
        include_str!("../../../apps/ui/shaders/alba_develop.wgsl"),
        r#"
@group(0) @binding(6) var<storage,read> test_input:array<vec4f>;
@group(0) @binding(7) var<storage,read_write> test_output:array<vec4f>;
@compute @workgroup_size(64)
fn canvas_test(@builtin(global_invocation_id) id:vec3u){
    var v=global_tone(test_input[id.x].xyz);
    if u.homog_r2.w>0.5 {v=apply_tone_curve(v);}
    test_output[id.x]=vec4f(encode_output(apply_look(v)),1.0);
}"#
    );
    let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("canvas_test"),
        compilation_options: Default::default(),
        cache: None,
    });
    let mut input = chart(8192);
    input[0] = [0.18, 0.18, 0.18, 1.];
    let buffer = |contents: &[u8], usage| {
        dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage,
        })
    };
    let src = buffer(bytemuck::cast_slice(&input), Usage::STORAGE);
    let dst = buffer(
        bytemuck::cast_slice(&input),
        Usage::STORAGE | Usage::COPY_SRC,
    );
    let look = alba_color::lut::builtin_lut("alpine-dawn").unwrap();
    let texture = |dimension, width, height, depth, data: &[u8]| {
        dev.create_texture_with_data(
            &gpu.queue,
            &wgpu::TextureDescriptor {
                texture_binding_view_dimension: None,
                label: None,
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: depth,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::default(),
            data,
        )
        .create_view(&Default::default())
    };
    let lut_bytes: Vec<_> = look
        .values
        .iter()
        .flat_map(|v| v.extend(1.).to_array().map(|x| (x * 255.).round() as u8))
        .collect();
    let lut = texture(wgpu::TextureDimension::D3, 17, 17, 17, &lut_bytes);
    // 直线的两端切线均等于斜率，依照画布 Hermite 基函数的求值顺序生成 RGBA8。
    let curves: Vec<_> = (0..256)
        .flat_map(|i| {
            [0.75, 0.875, 0.625, 0.5].map(|s| {
                let t = i as f64 / 255.;
                let a = t * t;
                let b = a * t;
                let y = (b - 2. * a + t) * s + (-2. * b + 3. * a) * s + (b - a) * s;
                (y * 255.).round() as u8
            })
        })
        .collect();
    let curve = texture(wgpu::TextureDimension::D2, 256, 1, 1, &curves);
    let mut stage = gpu.cache(&input, Some(&look), None).unwrap();
    for (mode, mapper) in [
        ToneMapper::Agx,
        ToneMapper::Sigmoid,
        ToneMapper::Filmic,
        ToneMapper::Neutral,
    ]
    .into_iter()
    .enumerate()
    {
        for style in 0..3 {
            let mut g = if style == 0 {
                GlobalWhiteboxParams::default()
            } else {
                params()
            };
            if style == 2 {
                g.saturation = -100.;
            }
            g.tone_mapper = mapper.clone();
            g.tone_curve = Default::default();
            let strength = if style == 0 { 0. } else { 0.7 };
            if style != 0 {
                g.tone_curve.red = vec![[0., 0.], [1., 0.75]];
                g.tone_curve.green = vec![[0., 0.], [1., 0.875]];
                g.tone_curve.blue = vec![[0., 0.], [1., 0.625]];
                g.tone_curve.luma = vec![[0., 0.], [1., 0.5]];
            }
            let mut u = [0f32; 112];
            u[..12].copy_from_slice(&[
                g.exposure_ev,
                g.contrast,
                g.highlights,
                g.shadows,
                g.whites,
                g.blacks,
                0.,
                0.,
                g.vibrance,
                g.saturation,
                strength,
                mode as f32,
            ]);
            for (i, b) in g.hsl.iter().enumerate() {
                u[64 + i * 4..67 + i * 4].copy_from_slice(&[
                    b.hue_shift_deg / 30.,
                    b.chroma / 100.,
                    b.lightness / 100.,
                ]);
            }
            let grade = &g.color_grading;
            for (i, w) in [
                &grade.shadows,
                &grade.midtones,
                &grade.highlights,
                &grade.global,
            ]
            .iter()
            .enumerate()
            {
                u[96 + i * 4..99 + i * 4].copy_from_slice(&[
                    w.hue_deg.to_radians(),
                    w.chroma / 100.,
                    w.luminance / 100.,
                ]);
            }
            u[63] = f32::from(style != 0);
            u[99] = grade.balance / 100.;
            u[103] = grade.blending / 100.;
            u[107] = f32::from(style != 0);
            u[111] = u[107];
            let uniform = buffer(bytemuck::cast_slice(&u), Usage::UNIFORM);
            let group = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    (0, uniform.as_entire_binding()),
                    (3, wgpu::BindingResource::TextureView(&lut)),
                    (4, wgpu::BindingResource::TextureView(&curve)),
                    (6, src.as_entire_binding()),
                    (7, dst.as_entire_binding()),
                ]
                .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource }),
            });
            let mut encoder = dev.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(input.len() as u32 / 64, 1, 1);
            }
            gpu.queue.submit([encoder.finish()]);
            let canvas = gpu.read_buffer(&dst).unwrap();
            let mut finish = Finish::new(&g);
            finish.look = Some(&look);
            finish.strength = strength;
            let cpu = finish.cpu(&input);
            stage.dispatch(&g, Vec3::ONE, strength).unwrap();
            let dx = stage.read().unwrap();
            if style == 2 {
                for v in canvas.iter().chain(&cpu).chain(&dx) {
                    assert!(v[0] == v[1] && v[1] == v[2]);
                }
            }
            if style == 0 && mode < 2 {
                assert!((canvas[0][0] - 0.46).abs() < 0.002);
            }
            compare(&cpu, &canvas, false);
            compare(&cpu, &dx, false);
        }
    }
}
