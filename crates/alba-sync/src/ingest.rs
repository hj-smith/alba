//! 在有方向校正的 sRGB 缩略图上估算品味特征，原图字节不改写。
use alba_model::{AlbaError, AssetId, Extra, Result, SceneBucket};
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, RgbImage};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::Cursor;

/// 分享时的喜好，未表态按仅供参考处理。
#[derive(Default, Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Sentiment {
    Love,
    Like,
    #[default]
    ReferenceOnly,
    Dislike,
}

/// 仅更新实际提供的字段，空字符串、空数组可清空旧值。
#[derive(Default, Deserialize, Clone)]
pub struct Patch {
    pub note: Option<String>,
    pub tags: Option<Vec<String>>,
    pub scene_bucket: Option<SceneBucket>,
    pub sentiment: Option<Sentiment>,
}
/// 两种上传编码共用的元数据。
#[derive(Default, Deserialize, Clone)]
#[serde(default)]
pub struct Metadata {
    #[serde(flatten)]
    pub patch: Patch,
    pub filename: Option<String>,
    pub source_app: Option<String>,
    pub source_url: Option<String>,
    pub trigger_llm_analysis: bool,
}
/// 暗、中、亮各区的 OkLab 均值及相应极坐标，色相单位为度。
#[derive(Default, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Centroid {
    pub count: u32,
    pub l: f64,
    pub a: f64,
    pub b: f64,
    pub chroma: f64,
    pub hue_deg: Option<f64>,
    #[serde(flatten)]
    pub extra: Extra,
}
/// 横轴冷 -1 至暖 +1，纵轴为 95% 与 5% 亮度差。
#[derive(Default, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct OkLabSummary {
    pub lightness_percentiles: [f64; 5],
    pub shadows: Centroid,
    pub midtones: Centroid,
    pub highlights: Centroid,
    pub warmth: f64,
    pub contrast: f64,
    #[serde(flatten)]
    pub extra: Extra,
}

/// 可交给目录适配器的原片、WebP 和特征。
pub struct Prepared {
    pub bytes: Vec<u8>,
    pub thumb: Vec<u8>,
    pub sha256: String,
    pub asset_id: AssetId,
    pub palette_hex: [String; 5],
    pub oklab_summary: OkLabSummary,
}

fn lab([r, g, b]: [u8; 3]) -> [f64; 3] {
    let [r, g, b] = [r, g, b].map(|x| {
        let v = x as f64 / 255.;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    });
    let l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).cbrt();
    let m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).cbrt();
    let s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).cbrt();
    [
        0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
    ]
}

#[derive(Clone, Copy)]
struct Sample {
    lab: [f64; 3],
    rgb: [u8; 3],
}

// 沿 OkLab 中跨度最大的轴递归中位切分，再取距各组质心最近的真实颜色。
fn palette(samples: &mut [Sample]) -> [String; 5] {
    let mut groups = vec![samples];
    while groups.len() < 5 {
        let mut choice = (0, 0, -1.);
        for (i, group) in groups.iter().enumerate() {
            if group.len() < 2 {
                continue;
            }
            for axis in 0..3 {
                let (lo, hi) = group
                    .iter()
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| {
                        (lo.min(p.lab[axis]), hi.max(p.lab[axis]))
                    });
                let score = (hi - lo) * (group.len() as f64).sqrt();
                if score > choice.2 {
                    choice = (i, axis, score);
                }
            }
        }
        let (index, axis, _) = choice;
        let g = groups.swap_remove(index);
        g.sort_unstable_by(|x, y| x.lab[axis].total_cmp(&y.lab[axis]));
        let half = g.len() / 2;
        // 相同颜色尽量留在同一组，只有单色图需要重复色块。
        let mid = (1..g.len())
            .filter(|&i| g[i - 1].lab[axis] != g[i].lab[axis])
            .min_by_key(|i| i.abs_diff(half))
            .unwrap_or(half);
        let (left, right) = g.split_at_mut(mid);
        groups.extend([left, right]);
    }
    let mut colors = groups
        .into_iter()
        .map(|g| {
            let mean: [f64; 3] =
                std::array::from_fn(|i| g.iter().map(|p| p.lab[i]).sum::<f64>() / g.len() as f64);
            let distance = |s: &Sample| (0..3).map(|i| (s.lab[i] - mean[i]).powi(2)).sum::<f64>();
            *g.iter()
                .min_by(|x, y| distance(x).total_cmp(&distance(y)))
                .expect("中位切分保留非空色组")
        })
        .collect::<Vec<_>>();
    colors.sort_by(|x, y| x.lab[0].total_cmp(&y.lab[0]));
    std::array::from_fn(|i| {
        let [r, g, b] = colors[i].rgb;
        format!("#{r:02X}{g:02X}{b:02X}")
    })
}

fn stats(rgb: &RgbImage) -> (OkLabSummary, [String; 5]) {
    let mut zones: [Centroid; 3] = Default::default();
    let mut light = Vec::new();
    let mut colors = Vec::new();
    let mut warmth = 0.;
    for (i, p) in rgb.pixels().enumerate() {
        let [l, a, b] = lab(p.0);
        light.push(l);
        warmth += 0.5 * a + 0.8660254 * b;
        let zone = &mut zones[if l < 1. / 3. {
            0
        } else if l < 2. / 3. {
            1
        } else {
            2
        }];
        zone.count += 1;
        zone.l += l;
        zone.a += a;
        zone.b += b;
        if i % 13 == 0 {
            colors.push(Sample {
                lab: [l, a, b],
                rgb: p.0,
            });
        }
    }
    for z in &mut zones {
        if z.count == 0 {
            continue;
        }
        z.l /= z.count as f64;
        z.a /= z.count as f64;
        z.b /= z.count as f64;
        z.chroma = z.a.hypot(z.b);
        if z.chroma > 1e-6 {
            z.hue_deg = Some(z.b.atan2(z.a).to_degrees().rem_euclid(360.));
        }
    }
    light.sort_unstable_by(f64::total_cmp);
    let q = [5, 25, 50, 75, 95].map(|p| light[((light.len() - 1) * p + 50) / 100]);
    let [shadows, midtones, highlights] = zones;
    (
        OkLabSummary {
            lightness_percentiles: q,
            shadows,
            midtones,
            highlights,
            warmth: (warmth / light.len() as f64 / 0.2).clamp(-1., 1.),
            contrast: q[4] - q[0],
            extra: Extra::new(),
        },
        palette(&mut colors),
    )
}

/// HEIC 使用手机随原图提供的 JPEG 预览，或容器中的嵌入 JPEG。
pub fn prepare(bytes: Vec<u8>, preview: Option<&[u8]>) -> Result<Prepared> {
    let input = if bytes.get(4..8) == Some(b"ftyp") {
        preview
            .or_else(|| {
                bytes
                    .windows(3)
                    .position(|w| w == [255, 216, 255])
                    .map(|i| &bytes[i..])
            })
            .ok_or_else(|| {
                AlbaError::Unsupported("请随 HEIC 附上 preview，或从手机导出 JPEG".into())
            })?
    } else {
        &bytes
    };
    let decode = |e: image::ImageError| AlbaError::Decode(e.to_string());
    let format = image::guess_format(input).map_err(decode)?;
    let mut decoder = ImageReader::with_format(Cursor::new(input), format)
        .into_decoder()
        .map_err(decode)?;
    image::Limits::default()
        .reserve(decoder.total_bytes())
        .map_err(decode)?;
    let orientation = decoder.orientation().map_err(decode)?;
    let mut img = DynamicImage::from_decoder(decoder).map_err(decode)?;
    img.apply_orientation(orientation);
    let thumb = DynamicImage::ImageRgba8(img.thumbnail(512, 512).into_rgba8());
    let (oklab_summary, palette_hex) = stats(&thumb.to_rgb8());
    let mut output = Cursor::new(Vec::new());
    thumb
        .write_to(&mut output, ImageFormat::WebP)
        .map_err(decode)?;
    Ok(Prepared {
        sha256: format!("{:x}", Sha256::digest(&bytes)),
        asset_id: AssetId::from_bytes(&bytes),
        bytes,
        thumb: output.into_inner(),
        oklab_summary,
        palette_hex,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn oklab_primaries_and_neutral() {
        let [l, a, b] = lab([255, 0, 0]);
        assert!(
            (l - 0.627955).abs() < 1e-6
                && (a - 0.224863).abs() < 1e-6
                && (b - 0.125846).abs() < 1e-6
        );
        let [l, a, b] = lab([255; 3]);
        assert!((l - 1.).abs() < 1e-6 && a.hypot(b) < 1e-6);
    }
}
