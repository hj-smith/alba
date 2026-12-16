use alba_color::lut::Cube;
use alba_model::ColorDomain;
use glam::{Vec3, vec3};
use std::{fs, path::Path};
/// 独立 f64 参照，按八角权重与六种重心组合直接累加。
fn reference(grid: &[[f64; 3]], n: usize, v: Vec3) -> (Vec3, Vec3) {
    let x = v.to_array().map(|t| f64::from(t) * (n - 1) as f64);
    let a = x.map(|t| (t as usize).min(n - 2));
    let [r, g, b] = std::array::from_fn(|i| x[i] - a[i] as f64);
    let (i, j, h, m, l) = if r >= g {
        if g >= b {
            (1, 3, r, g, b)
        } else if r >= b {
            (1, 5, r, b, g)
        } else {
            (4, 5, b, r, g)
        }
    } else if r >= b {
        (2, 3, g, r, b)
    } else if g >= b {
        (2, 6, g, b, r)
    } else {
        (4, 6, b, g, r)
    };
    let node =
        |k: usize| grid[a[0] + (k & 1) + n * (a[1] + ((k >> 1) & 1) + n * (a[2] + (k >> 2)))];
    let mut tri = [0.; 3];
    let mut tet = [0.; 3];
    for c in 0..3 {
        for k in 0..8 {
            let weight = if k & 1 == 0 { 1. - r } else { r }
                * if k & 2 == 0 { 1. - g } else { g }
                * if k & 4 == 0 { 1. - b } else { b };
            tri[c] += node(k)[c] * weight;
        }
        tet[c] =
            node(0)[c] * (1. - h) + node(i)[c] * (h - m) + node(j)[c] * (m - l) + node(7)[c] * l;
    }
    (
        Vec3::from_array(tri.map(|x| x as f32)),
        Vec3::from_array(tet.map(|x| x as f32)),
    )
}
#[test]
fn library() {
    let Ok(raw_index) = std::env::var("ALBA_PRESET_VALIDATION_INDEX") else {
        eprintln!("未设置 ALBA_PRESET_VALIDATION_INDEX，跳过外部商业预设验证");
        return;
    };
    let index = Path::new(&raw_index);
    if !index.exists() {
        eprintln!("外部预设验证索引不存在，跳过外部数据");
        return;
    }
    let json: serde_json::Value = serde_json::from_slice(&fs::read(index).unwrap()).unwrap();
    for id in ["P0063", "P0064", "P0065"] {
        let row = json["results"]
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["id_at_validation"] == id)
            .unwrap();
        let data = fs::read_to_string(row["source"].as_str().unwrap()).unwrap();
        let cube = Cube::parse(&data).unwrap();
        assert_eq!(cube.domain, ColorDomain::Rec709);
        assert!(cube.gamma24);
        let grid: Vec<[f64; 3]> = data
            .lines()
            .filter_map(|s| {
                let mut t = s.split_whitespace();
                Some([
                    t.next()?.parse().ok()?,
                    t.next()?.parse().ok()?,
                    t.next()?.parse().ok()?,
                ])
            })
            .collect();
        let mut dt = 0f32;
        let mut df = 0f32;
        let mut spread = 0f32;
        for i in 0..4096 {
            let p = vec3(
                i as f32 / 4095.,
                (i * 73 % 4096) as f32 / 4095.,
                (i * 197 % 4096) as f32 / 4095.,
            );
            let (t, f) = reference(&grid, cube.size, p);
            dt = dt.max((cube.trilinear(p) - t).abs().max_element());
            df = df.max((cube.sample(p) - f).abs().max_element());
            spread = spread.max((t - f).abs().max_element());
        }
        println!(
            "{id} {} n={} tri={dt:.9} tet={df:.9} delta={spread:.9}",
            row["semantic_sha256"], cube.size
        );
        assert!(dt < 0.000002 && df < 0.000002 && spread > 0.);
    }
}
#[test]
fn identity_and_domain() {
    for domain in [
        ColorDomain::AdobeRgb,
        ColorDomain::Srgb,
        ColorDomain::Rec709,
    ] {
        let mut c = Cube::identity(33);
        c.domain = domain;
        for v in [vec3(-0.05, 0.4, 1.3), vec3(0.13, 0.26, 0.9), Vec3::ONE] {
            assert!((c.apply(v, 1.) - v).abs().max_element() < 1e-6);
            c.values.fill(Vec3::ONE);
            assert_eq!(c.apply(v, 0.), v);
            assert!((c.apply(v, 0.5) - v.lerp(c.apply(v, 1.), 0.5)).length() < 1e-6);
            c.values = Cube::identity(33).values;
        }
    }
}
