//! 双段分通道溢出与死黑诊断：场景线性 f32 段看 >1.0 / <0.0，输出 sRGB 8 位段看 ≥254 / ≤2。
//! 每个通道单独统计，单通道红溢出也逃不掉。

use alba_model::ImageF32;
use image::RgbImage;
use serde::{Deserialize, Serialize};

/// 场景线性段读数（占比均为 0…1）。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LinearClipStats {
    pub pixels: u64,
    /// R/G/B 各自 > 1.0 的像素占比
    pub over_frac: [f64; 3],
    /// R/G/B 各自 < 0.0 的像素占比（色域外负值）
    pub under_frac: [f64; 3],
    /// 任一通道 > 1.0
    pub over_any_frac: f64,
    /// 任一通道 < 0.0
    pub under_any_frac: f64,
    /// NaN / 无穷值个数（按分量计）
    pub non_finite: u64,
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub mean: [f64; 3],
}

/// 输出 sRGB 8 位段读数（占比均为 0…1）。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct OutputClipStats {
    pub pixels: u64,
    /// R/G/B 各自 ≥ 254
    pub clip_frac: [f64; 3],
    /// 三通道全 ≥ 254（纯白死白）
    pub clip_all_frac: f64,
    /// 任一通道 ≥ 254
    pub clip_any_frac: f64,
    /// R/G/B 各自 ≤ 2
    pub black_frac: [f64; 3],
    /// 三通道全 ≤ 2（死黑）
    pub dead_black_frac: f64,
    pub mean: [f64; 3],
    /// 亮度直方图，64 档（每档 4 个码值）
    pub luma_histogram_64: Vec<u64>,
}

/// 两段读数合在一起。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Diagnostics {
    pub linear: Option<LinearClipStats>,
    pub output: Option<OutputClipStats>,
}

pub fn linear_stats(img: &ImageF32) -> LinearClipStats {
    let mut over = [0u64; 3];
    let mut under = [0u64; 3];
    let (mut over_any, mut under_any, mut non_finite) = (0u64, 0u64, 0u64);
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    let mut sum = [0f64; 3];
    for px in img.data.as_chunks::<3>().0 {
        let (mut o, mut u) = (false, false);
        for c in 0..3 {
            let v = px[c];
            if !v.is_finite() {
                non_finite += 1;
                continue;
            }
            if v > 1.0 {
                over[c] += 1;
                o = true;
            }
            if v < 0.0 {
                under[c] += 1;
                u = true;
            }
            min[c] = min[c].min(v);
            max[c] = max[c].max(v);
            sum[c] += v as f64;
        }
        over_any += u64::from(o);
        under_any += u64::from(u);
    }
    let n = (img.data.len() / 3) as u64;
    let f = |k: u64| k as f64 / n.max(1) as f64;
    LinearClipStats {
        pixels: n,
        over_frac: over.map(f),
        under_frac: under.map(f),
        over_any_frac: f(over_any),
        under_any_frac: f(under_any),
        non_finite,
        min,
        max,
        mean: sum.map(|s| s / n.max(1) as f64),
    }
}

pub fn output_stats(img: &RgbImage) -> OutputClipStats {
    let mut clip = [0u64; 3];
    let mut black = [0u64; 3];
    let (mut all, mut any, mut dead) = (0u64, 0u64, 0u64);
    let mut sum = [0f64; 3];
    let mut hist = vec![0u64; 64];
    for p in img.as_raw().as_chunks::<3>().0 {
        let [r, g, b] = *p;
        for (c, v) in p.iter().enumerate() {
            clip[c] += u64::from(*v >= 254);
            black[c] += u64::from(*v <= 2);
            sum[c] += *v as f64;
        }
        all += u64::from(r >= 254 && g >= 254 && b >= 254);
        any += u64::from(r >= 254 || g >= 254 || b >= 254);
        dead += u64::from(r <= 2 && g <= 2 && b <= 2);
        // 亮度按 Rec.709 权重，整数近似（×10000）
        let l = (2126 * r as u32 + 7152 * g as u32 + 722 * b as u32 + 5000) / 10000;
        hist[(l.min(255) / 4) as usize] += 1;
    }
    let n = img.width() as u64 * img.height() as u64;
    let f = |k: u64| k as f64 / n.max(1) as f64;
    OutputClipStats {
        pixels: n,
        clip_frac: clip.map(f),
        clip_all_frac: f(all),
        clip_any_frac: f(any),
        black_frac: black.map(f),
        dead_black_frac: f(dead),
        mean: sum.map(|s| s / n.max(1) as f64),
        luma_histogram_64: hist,
    }
}

fn pct(v: f64) -> String {
    format!("{:.2}%", v * 100.0)
}

impl Diagnostics {
    /// 一段中文读数，给大模型或界面直接看。
    pub fn summary_zh(&self) -> String {
        let mut out = Vec::new();
        if let Some(l) = &self.linear {
            out.push(format!(
                "线性段：>1.0 溢出 R {} / G {} / B {}（任一 {}）；<0 负值 R {} / G {} / B {}；最大值 R {:.3} G {:.3} B {:.3}{}",
                pct(l.over_frac[0]),
                pct(l.over_frac[1]),
                pct(l.over_frac[2]),
                pct(l.over_any_frac),
                pct(l.under_frac[0]),
                pct(l.under_frac[1]),
                pct(l.under_frac[2]),
                l.max[0],
                l.max[1],
                l.max[2],
                if l.non_finite > 0 { format!("；NaN/无穷 {} 个", l.non_finite) } else { String::new() }
            ));
        }
        if let Some(o) = &self.output {
            out.push(format!(
                "输出段：≥254 R {} / G {} / B {}（三通道全白 {}，任一 {}）；≤2 死黑 {}（R {} / G {} / B {}）",
                pct(o.clip_frac[0]),
                pct(o.clip_frac[1]),
                pct(o.clip_frac[2]),
                pct(o.clip_all_frac),
                pct(o.clip_any_frac),
                pct(o.dead_black_frac),
                pct(o.black_frac[0]),
                pct(o.black_frac[1]),
                pct(o.black_frac[2]),
            ));
        }
        out.join("\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alba_model::ColorDomain;
    use image::Rgb;

    #[test]
    fn single_red_channel_overflow_is_caught() {
        // 100 像素：10 个只有红通道溢出，5 个负蓝，其余正常
        let mut img = ImageF32::new(10, 10, ColorDomain::LinearRec2020);
        for i in 0..100u32 {
            let rgb = match i {
                0..10 => [1.6, 0.4, 0.3],
                10..15 => [0.2, 0.2, -0.05],
                _ => [0.5, 0.5, 0.5],
            };
            img.set_pixel(i % 10, i / 10, rgb);
        }
        let s = linear_stats(&img);
        assert_eq!(s.over_frac, [0.10, 0.0, 0.0]);
        assert_eq!(s.under_frac, [0.0, 0.0, 0.05]);
        assert_eq!(s.over_any_frac, 0.10);
        assert_eq!(s.max[0], 1.6);
    }

    #[test]
    fn output_counts_per_channel_white_and_black() {
        let mut img = RgbImage::from_pixel(10, 10, Rgb([120, 120, 120]));
        for x in 0..10 {
            img.put_pixel(x, 0, Rgb([255, 200, 180])); // 单红溢出
            img.put_pixel(x, 1, Rgb([255, 255, 254])); // 全白
            img.put_pixel(x, 2, Rgb([0, 1, 2])); // 死黑
        }
        let s = output_stats(&img);
        assert_eq!(s.clip_frac, [0.2, 0.1, 0.1]);
        assert_eq!(s.clip_all_frac, 0.1);
        assert_eq!(s.clip_any_frac, 0.2);
        assert_eq!(s.dead_black_frac, 0.1);
        assert_eq!(s.luma_histogram_64.iter().sum::<u64>(), 100);
        let d = Diagnostics {
            linear: None,
            output: Some(s),
        };
        assert!(d.summary_zh().contains("R 20.00%"));
    }
}
