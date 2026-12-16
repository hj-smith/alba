use alba_color::{
    geometry::{self, Opcode, WarpRectilinear},
    icc,
    lut::decode_srgb,
    matrix,
    sensor::{self, Bayer, BlackPattern},
};
use alba_model::{ColorDomain, GlobalWhiteboxParams, RawInfo, SensorFrame, SensorLayout};
use alba_pipeline::{
    demosaic::{preview, rcd, reconstruct},
    develop,
};
use glam::{Vec3, vec2, vec3};
fn frame(w: usize, h: usize, b: Bayer, pixel: impl Fn(usize, usize) -> Vec3) -> SensorFrame {
    let info = RawInfo {
        width: w as u32,
        height: h as u32,
        layout: SensorLayout::Cfa {
            width: 2,
            height: 2,
            colors: b.0.map(|c| c as u8).to_vec(),
        },
        white_level: [10000.; 4],
        bits_per_sample: 14,
        ..Default::default()
    };
    let data = (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            (pixel(x, y)[b.at(x, y)].min(1.) * 10000.).round() as u16
        })
        .collect();
    SensorFrame { info, data }
}
#[test]
fn codes() {
    let mut v: Vec<_> = (0..16300).collect();
    v.extend([16320; 150]);
    v.push(16383);
    assert_eq!(sensor::detect_white(&v, 14, None), 16320. * 0.995);
    assert_eq!(sensor::detect_white(&[65535; 80], 16, Some(62400.)), 62400.);
    let mut f = frame(4, 2, Bayer::RGGB, |_, _| Vec3::ZERO);
    f.info.white_level = [62400.; 4];
    f.data = vec![98, 210, 63000, 62400, 220, 62400, 62500, 63000];
    let pattern = BlackPattern {
        width: 1,
        height: 1,
        channels: 3,
        levels: &[100., 200., 300.],
    };
    let m = sensor::normalize(&f, Some(&pattern)).unwrap();
    assert!(m.masks[0].partial() && m.masks[1].full());
    assert!(m.samples[0] < 0. && m.samples[2] > 1.);
    assert!((m.samples[1] - 10. / 62200.).abs() < 1e-8);
}
#[test]
fn phases() {
    for b in [Bayer::RGGB, Bayer::BGGR, Bayer::GRBG, Bayer::GBRG] {
        let rgb = vec3(0.23, 0.45, 0.72);
        let mut f = frame(19, 17, b, |_, _| rgb);
        let m = sensor::normalize(&f, None).unwrap();
        let a = rcd(&m);
        let p = preview(&m);
        assert_eq!(p.len(), 72);
        assert_eq!(a.len(), 323);
        for v in a.iter().chain(&p) {
            assert!((*v - rgb).abs().max_element() < 2e-6)
        }
        f.info.forward_matrix_1 = Some([0.96422, 0., 0., 0., 1., 0., 0., 0., 0.82521]);
        let out = develop(&f, &GlobalWhiteboxParams::default(), 5000., rgb, &[], false).unwrap();
        assert!((out[0] - Vec3::splat(0.45)).abs().max_element() < 0.00001);
        let edge = frame(32, 28, b, |x, _| {
            Vec3::splat(if x < 16 { 0.1 } else { 0.8 })
        });
        let m = sensor::normalize(&edge, None).unwrap();
        let out = rcd(&m);
        for (i, v) in out.iter().enumerate() {
            assert_eq!(v[b.at(i % 32, i / 32)], m.samples[i]);
            assert!((v.y - m.samples[i]).abs() < 0.001)
        }
    }
}
#[test]
fn ramp() {
    let f = frame(256, 32, Bayer::RGGB, |x, y| {
        let z = 0.6 + 0.8 * ((x / 2) as f32 / 127.) + 0.03 * ((y / 2) as f32 * 1.8).sin();
        z * vec3(1., 0.51, 0.34)
    });
    let mut m = sensor::normalize(&f, None).unwrap();
    let hard = preview(&m);
    reconstruct(&mut m, 0.);
    assert_eq!(preview(&m), hard);
    reconstruct(&mut m, 1.);
    let rec = preview(&m);
    let eval = |rgb: &[Vec3]| {
        let mut texture = 0.;
        let mut hue = 0.;
        let angle = |v: Vec3| matrix::polar(matrix::xyz_to_lab(matrix::xyz() * v)).z;
        let target = angle(vec3(1., 0.51, 0.34));
        for x in 80..128 {
            let col: Vec<_> = (0..16).map(|y| rgb[y * 128 + x]).collect();
            let avg = col.iter().map(|v| v.x).sum::<f32>() / 16.;
            for v in col {
                texture += (v.x - avg).powi(2);
                hue += (angle(v) - target).abs().to_degrees()
            }
        }
        (texture / 768., hue / 768.)
    };
    let a = eval(&hard);
    let b = eval(&rec);
    println!("ramp variance / hue_deg {a:?} -> {b:?}");
    assert!(b.0 > 0.0003 && b.0 > a.0 && b.1 < a.1 * 0.1);
}
#[test]
fn warp_grid() {
    // 以独立 f64 定点求逆生成原图，每条网格线由坐标场的整数等值线表示。
    let (w, h) = (321, 241);
    let source: Vec<Vec3> = (0..w * h)
        .map(|i| {
            let a = ((i % w) as f64 - 160.) / 200.;
            let b = ((i / w) as f64 - 120.) / 200.;
            let (mut x, mut y) = (a, b);
            for _ in 0..32 {
                let r = x * x + y * y;
                let f = 1. - 0.14 * r + 0.035 * r * r - 0.005 * r * r * r;
                let tx = 0.006 * x * y - 0.002 * (3. * x * x + y * y);
                let ty = -0.004 * x * y + 0.003 * (x * x + 3. * y * y);
                x = (a - tx) / f;
                y = (b - ty) / f;
            }
            vec3((160. + 200. * x) as f32, (120. + 200. * y) as f32, 1.)
        })
        .collect();
    let op = Opcode::Warp(WarpRectilinear {
        center: vec2(0.5, 0.5),
        coefficients: vec![[1., -0.14, 0.035, -0.005, 0.003, -0.002]],
    });
    let rect = geometry::resample(&source, w, h, &[op]);
    let mut max = 0f32;
    for (i, v) in rect.iter().enumerate() {
        let (x, y) = (i % w, i / w);
        if x % 20 == 0 {
            max = max.max((v.x - x as f32).abs())
        }
        if y % 20 == 0 {
            max = max.max((v.y - y as f32).abs())
        }
    }
    println!("grid max={max:.8} px");
    assert!(max < 0.5)
}
#[test]
fn opcode_list() {
    let mut b = vec![];
    for n in [2u32, 9, 0x01030000, 0, 92, 0, 0, 4, 4, 1, 2, 1, 2, 2, 2] {
        b.extend(n.to_be_bytes())
    }
    for n in [0.5f64, 0.5, 0.125, 0.125] {
        b.extend(n.to_be_bytes())
    }
    b.extend(1u32.to_be_bytes());
    for v in [1f32, 2., 3., 4.] {
        b.extend(v.to_be_bytes())
    }
    for n in [1u32, 0x01030000, 0, 68, 1] {
        b.extend(n.to_be_bytes())
    }
    for v in [1f64, 0., 0., 0., 0., 0., 0.5, 0.5] {
        b.extend(v.to_be_bytes())
    }
    let ops = geometry::parse(&b).unwrap();
    let a = geometry::resample(&[Vec3::ONE; 16], 4, 4, &ops);
    assert_eq!(a[1], Vec3::ONE);
    assert_eq!(a[4], vec3(1., 2., 2.));
    assert_eq!(a[14], vec3(1., 4., 4.));
}
#[test]
fn gray_axis_and_shoulder() {
    use alba_color::tonemap::{agx, sigmoid};
    for op in [agx, sigmoid] {
        assert!((op(Vec3::splat(0.18)) - Vec3::splat(0.18)).length() < 0.00001);
        let mut last = 0.;
        for i in 0..512 {
            let gray = op(Vec3::splat(2f32.powf(i as f32 / 20. - 16.)));
            assert!(
                gray.min_element() >= last - 0.000001
                    && (gray.max_element() - gray.min_element()) < 0.000002
            );
            last = gray.min_element();
        }
    }
    let hue = vec3(1., 0.5, 0.2);
    let chroma = |x| matrix::polar(matrix::xyz_to_lab(matrix::xyz() * agx(hue * x))).y;
    // 沿同一颜色方向检查整段肩部，直到最弱原色也超过 AgX 白点。
    let shoulder = [2., 4., 8., 16., 32., 64., 128.].map(chroma);
    println!("AgX OkLCh C={shoulder:?}");
    assert!(shoulder.windows(2).all(|a| a[1] <= a[0] + 0.000001));
    assert!(shoulder[6] < 0.00001);
}
#[test]
fn color() {
    for v in [vec3(-0.01, 0.01, 2.4), Vec3::ONE, Vec3::X, Vec3::Y, Vec3::Z] {
        let lab = matrix::xyz_to_lab(matrix::xyz() * v);
        let back =
            matrix::xyz().inverse() * matrix::lab_to_xyz(matrix::cartesian(matrix::polar(lab)));
        assert!((back - v).abs().max_element() < 4e-6);
    }
    let mut info = RawInfo {
        color_matrix_1: Some([1., 0., 0., 0., 1., 0., 0., 0., 1.]),
        color_matrix_2: Some([1.1, 0., 0., 0., 1., 0., 0., 0., 0.9]),
        ..Default::default()
    };
    let t = 2. / (1. / 2856. + 1. / 6504.);
    assert!((matrix::weight(t, 2856., 6504.) - 0.5).abs() < 1e-6);
    let neutral = vec3(0.43, 1., 0.8);
    let (wb, m) = matrix::camera(&info, t, neutral).unwrap();
    assert!((m * (wb * neutral) - Vec3::ONE).abs().max_element() < 2e-6);
    info.forward_matrix_1 = Some([0.96422, 0., 0., 0., 1., 0., 0., 0., 0.82521]);
    info.forward_matrix_2 = Some([0., 0.96422, 0., 1., 0., 0., 0., 0., 0.82521]);
    let (_, m) = matrix::camera(&info, t, neutral).unwrap();
    assert!((m.x_axis - m.y_axis).length() < 2e-6);
    for d in [
        ColorDomain::Srgb,
        ColorDomain::DisplayP3,
        ColorDomain::AdobeRgb,
        ColorDomain::ProPhotoRgb,
    ] {
        let (codes, icc) =
            icc::encode16(&[0., 0., 0., 0.18, 0.18, 0.18, 1., 1., 1.], d.clone()).unwrap();
        println!("{d:?} {codes:?} ICC {} bytes", icc.len());
        assert!(codes[0] < 5 && codes[6] > 65490 && codes[3].abs_diff(codes[4]) < 50);
        if d == ColorDomain::Srgb {
            assert!((decode_srgb(codes[3] as f32 / 65535.) - 0.18).abs() < 0.0002)
        }
        let lut = icc::display_lut(&icc).unwrap();
        assert_eq!(lut.size, 33);
    }
}
