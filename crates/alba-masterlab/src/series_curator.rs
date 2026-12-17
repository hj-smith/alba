//! 跨机位组图光影连贯与智能叙事策展。

use std::collections::BTreeMap;

use alba_model::{AlbaEditRecipe, AlbaError, ColorDomain, Extra, ImageF32, Result};
use glam::Vec3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::util::{Y2020, expect_linear, percentile, px};

// ───────────────────────────── 组图一致性 ─────────────────────────────

/// 一帧（缩略线性图）的稳健统计特征。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FrameStats {
    pub id: String,
    /// 去杂光后亮度的 log2 中位数（曝光）
    pub log2_median: f32,
    /// 去杂光后 log2 亮度四分位距（反差）
    pub log2_iqr: f32,
    /// 中间调 ln(R/G) 中位数（白平衡红轴）
    pub log_rg: f32,
    /// 中间调 ln(B/G) 中位数（白平衡蓝轴）
    pub log_bg: f32,
    /// 黑位杂光底（亮度 0.5% 分位，线性）
    pub flare_floor: f32,
    #[serde(flatten)]
    pub extra: Extra,
}

impl FrameStats {
    /// 从场景线性 Rec.2020 缩略图统计（建议长边 128–512）。
    pub fn from_image(id: impl Into<String>, img: &ImageF32) -> Result<Self> {
        expect_linear(img, "组图统计")?;
        let n = img.width as usize * img.height as usize;
        let mut y: Vec<f32> = (0..n).map(|i| Y2020.dot(px(&img.data, i))).collect();
        let flare = percentile(&mut y, 0.005).max(0.0);
        let mut logs: Vec<f32> = y
            .iter()
            .filter(|&&v| v - flare > 1e-6)
            .map(|&v| (v - flare).log2())
            .collect();
        if logs.is_empty() {
            return Err(AlbaError::Decode("缩略图没有高于黑位的像素".into()));
        }
        let med = percentile(&mut logs, 0.5);
        let iqr = percentile(&mut logs, 0.75) - percentile(&mut logs, 0.25);
        let lo = percentile(&mut logs, 0.2);
        let hi = percentile(&mut logs, 0.9);
        let mut rg = Vec::new();
        let mut bg = Vec::new();
        for i in 0..n {
            let v = px(&img.data, i) - Vec3::splat(flare);
            let yl = Y2020.dot(v);
            if yl <= 1e-6 {
                continue;
            }
            let l = yl.log2();
            if l < lo || l > hi || v.min_element() <= 1e-7 {
                continue;
            }
            rg.push((v.x / v.y).ln());
            bg.push((v.z / v.y).ln());
        }
        Ok(Self {
            id: id.into(),
            log2_median: med,
            log2_iqr: iqr.max(1e-3),
            log_rg: if rg.is_empty() {
                0.0
            } else {
                percentile(&mut rg, 0.5)
            },
            log_bg: if bg.is_empty() {
                0.0
            } else {
                percentile(&mut bg, 0.5)
            },
            flare_floor: flare,
            extra: Extra::new(),
        })
    }
}

/// 对齐基准。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SeriesReference {
    /// 全组 Huber 稳健中心
    #[default]
    GroupRobust,
    /// 以某一帧为准
    Frame { index: usize },
}

/// 组图一致性对齐器。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SeriesColorContinuity {
    pub reference: SeriesReference,
    /// Huber 阈值（以 MAD 尺度计）
    pub huber_k: f32,
    pub align_exposure: bool,
    pub align_white_balance: bool,
    pub align_black: bool,
    pub align_contrast: bool,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for SeriesColorContinuity {
    fn default() -> Self {
        Self {
            reference: SeriesReference::GroupRobust,
            huber_k: 1.345,
            align_exposure: true,
            align_white_balance: true,
            align_black: true,
            align_contrast: true,
            extra: Extra::new(),
        }
    }
}

/// 一帧的一致性修正量：线性参数精确可逆，滑块值为对应的配方增量。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ContinuityCorrection {
    pub id: String,
    pub exposure_ev: f32,
    /// 亮度守恒白平衡增益（线性 Rec.2020，中性灰亮度不变）
    pub wb_gains: [f32; 3],
    /// 白平衡等效色温偏移（mired，负值 = 调暖）
    pub temperature_shift_mired: f32,
    /// 白平衡等效色调增量（配方 tint 口径）
    pub tint_shift: f32,
    /// 反差斜率（log 亮度绕基准中点缩放）
    pub contrast_slope: f32,
    /// 反差缩放支点（log2 亮度）
    pub pivot_log2: f32,
    /// 先减去本帧杂光底（线性）
    pub flare_remove: f32,
    /// 再加上基准杂光底（线性）
    pub flare_add: f32,
    /// 配方滑块增量
    pub recipe_contrast_delta: f32,
    pub recipe_blacks_delta: f32,
    #[serde(flatten)]
    pub extra: Extra,
}

/// 中性白平衡色温敏感度：日光附近 d ln(B/R) / d mired。
const BR_PER_MIRED: f32 = 0.0046;

impl ContinuityCorrection {
    /// 叠加到配方：曝光、色温（以 mired 偏移）、色调、反差、黑位。
    pub fn apply_to_recipe(&self, recipe: &mut AlbaEditRecipe, as_shot_temperature_k: f32) {
        let g = &mut recipe.global;
        g.exposure_ev += self.exposure_ev;
        let base = g.temperature_k.unwrap_or(as_shot_temperature_k).max(1000.0);
        g.temperature_k = Some(1e6 / (1e6 / base + self.temperature_shift_mired).max(40.0));
        g.tint = Some(g.tint.unwrap_or(0.0) + self.tint_shift);
        g.contrast = (g.contrast + self.recipe_contrast_delta).clamp(-100.0, 100.0);
        g.blacks = (g.blacks + self.recipe_blacks_delta).clamp(-100.0, 100.0);
    }

    /// 直接在线性 Rec.2020 像素上执行修正（验证与预览用）。
    pub fn apply_linear(&self, img: &ImageF32) -> Result<ImageF32> {
        expect_linear(img, "组图修正")?;
        let gain = Vec3::from(self.wb_gains) * 2f32.powf(self.exposure_ev);
        let pivot = 2f32.powf(self.pivot_log2);
        let s = self.contrast_slope;
        let mut out = ImageF32::new(img.width, img.height, ColorDomain::LinearRec2020);
        out.data
            .par_chunks_mut(3)
            .zip(img.data.par_chunks(3))
            .for_each(|(o, c)| {
                let mut v = (Vec3::new(c[0], c[1], c[2]) - Vec3::splat(self.flare_remove)) * gain;
                let y = Y2020.dot(v);
                if y > 1e-9 && (s - 1.0).abs() > 1e-6 {
                    v *= pivot * (y / pivot).powf(s) / y;
                }
                v += Vec3::splat(self.flare_add);
                o.copy_from_slice(&v.to_array());
            });
        Ok(out)
    }
}

/// Huber M 估计位置（中位数起步、MAD 尺度、IRLS）。
pub fn huber_location(xs: &[f32], k: f32) -> f32 {
    if xs.is_empty() {
        return 0.0;
    }
    let mut v = xs.to_vec();
    let mut loc = percentile(&mut v, 0.5);
    let mut dev: Vec<f32> = xs.iter().map(|x| (x - loc).abs()).collect();
    let scale = (percentile(&mut dev, 0.5) * 1.4826).max(1e-6);
    for _ in 0..30 {
        let (mut sw, mut sx) = (0.0f64, 0.0f64);
        for &x in xs {
            let r = (x - loc).abs() / scale;
            let w = if r <= k { 1.0 } else { k / r };
            sw += w as f64;
            sx += (w * x) as f64;
        }
        let next = (sx / sw) as f32;
        if (next - loc).abs() < 1e-7 {
            loc = next;
            break;
        }
        loc = next;
    }
    loc
}

impl SeriesColorContinuity {
    /// 计算每帧相对基准组的修正量。
    pub fn compute(&self, frames: &[FrameStats]) -> Result<Vec<ContinuityCorrection>> {
        if frames.is_empty() {
            return Err(AlbaError::NotFound("组图为空".into()));
        }
        let pick = |f: fn(&FrameStats) -> f32| -> f32 {
            match self.reference {
                SeriesReference::Frame { index } => f(&frames[index.min(frames.len() - 1)]),
                SeriesReference::GroupRobust => {
                    huber_location(&frames.iter().map(f).collect::<Vec<_>>(), self.huber_k)
                }
            }
        };
        let r_med = pick(|f| f.log2_median);
        let r_iqr = pick(|f| f.log2_iqr);
        let r_rg = pick(|f| f.log_rg);
        let r_bg = pick(|f| f.log_bg);
        let r_ratio = pick(|f| f.flare_floor / 2f32.powf(f.log2_median));
        Ok(frames
            .iter()
            .map(|f| {
                let (gr, gb) = if self.align_white_balance {
                    ((r_rg - f.log_rg).exp(), (r_bg - f.log_bg).exp())
                } else {
                    (1.0, 1.0)
                };
                let raw = Vec3::new(gr, 1.0, gb);
                let gains = raw / Y2020.dot(raw);
                let ev = if self.align_exposure {
                    r_med - f.log2_median
                } else {
                    0.0
                };
                let s = if self.align_contrast {
                    (r_iqr / f.log2_iqr.max(1e-3)).clamp(0.25, 4.0)
                } else {
                    1.0
                };
                let pivot = f.log2_median + ev;
                let (flare_remove, flare_add) = if self.align_black {
                    (f.flare_floor, r_ratio * 2f32.powf(pivot))
                } else {
                    (0.0, 0.0)
                };
                let net_black = (flare_add - flare_remove * 2f32.powf(ev)) / 2f32.powf(pivot);
                ContinuityCorrection {
                    id: f.id.clone(),
                    exposure_ev: ev,
                    wb_gains: gains.to_array(),
                    temperature_shift_mired: (gb / gr).ln() / BR_PER_MIRED,
                    tint_shift: 300.0 * (gr * gb).sqrt().log2(),
                    contrast_slope: s,
                    pivot_log2: pivot,
                    flare_remove,
                    flare_add,
                    recipe_contrast_delta: ((s - 1.0) * 100.0).clamp(-100.0, 100.0),
                    recipe_blacks_delta: (net_black * 1000.0).clamp(-100.0, 100.0),
                    extra: Extra::new(),
                }
            })
            .collect())
    }
}

// ───────────────────────────── 叙事策展 ─────────────────────────────

/// 一张照片的选片元数据。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PhotoMeta {
    pub id: String,
    /// 拍摄时间（Unix 毫秒，优先 EXIF DateTimeOriginal + 亚秒，见 [`read_capture_time_ms`]）。
    /// ≤ 0 表示未知：这张照片保留它在输入列表里的来源次序，不参与按时间重排。
    /// 不要填文件修改时间——复制会打乱它。
    pub timestamp_ms: i64,
    /// 清晰度 0…1
    pub sharpness: f32,
    /// 连拍组（同组只留一张）：选片里分好的连拍组 id
    pub burst_group: Option<String>,
    /// OkLab 颜色直方图：[0] 中性，[1..] 按 OkLCh 色相均分的色彩扇区；任意总和，内部归一
    pub oklab_hist: Vec<f32>,
    /// 边缘密度 0…1（纹理/细节丰富度）
    pub edge_density: f32,
    #[serde(flatten)]
    pub extra: Extra,
}

/// 叙事角色。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StoryRole {
    /// 开篇大景
    OpeningVista,
    /// 细节过渡
    DetailTransition,
    /// 色彩高潮
    ColorClimax,
    /// 静谧收尾
    QuietClosing,
}

/// 一张入选照片。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CuratedPick {
    pub id: String,
    /// 在组图中的顺序（0 起）
    pub position: usize,
    pub role: StoryRole,
    pub score: f32,
    pub reason: String,
}

/// 策展结果。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CuratedStory {
    pub picks: Vec<CuratedPick>,
    /// 被去重的照片：(去掉的, 保留的)
    pub removed_duplicates: Vec<(String, String)>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// 叙事节奏自动选片。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StoryAutoCurator {
    /// 无连拍组标记时，间隔小于此值且颜色接近视作同一连拍
    pub burst_gap_ms: i64,
    /// 近重复直方图 L1 距离阈值（0…2）
    pub near_dup_hist_dist: f32,
    /// 清晰度下限（候选不足时放宽）
    pub min_sharpness: f32,
    /// 细节过渡挑选时的多样性权重
    pub diversity_weight: f32,
    /// 色彩高潮所在位置（占全组比例）
    pub climax_position: f32,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for StoryAutoCurator {
    fn default() -> Self {
        Self {
            burst_gap_ms: 2000,
            near_dup_hist_dist: 0.12,
            min_sharpness: 0.25,
            diversity_weight: 0.35,
            climax_position: 0.7,
            extra: Extra::new(),
        }
    }
}

struct Feat {
    idx: usize,
    entropy: f32,
    colorful: f32,
    edge: f32,
    sharp: f32,
    time_rank: f32,
    hist: Vec<f32>,
}

/// 叙事时间线：有拍摄时间的照片按时间（同一时刻按 id）重排，
/// 时间未知（≤ 0）的照片留在它的来源次序位置上。与输入列表的复制/读取次序无关。
fn story_order(photos: &[PhotoMeta]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..photos.len()).collect();
    let slots: Vec<usize> = (0..photos.len())
        .filter(|&i| photos[i].timestamp_ms > 0)
        .collect();
    let mut timed = slots.clone();
    timed.sort_by(|&a, &b| {
        photos[a]
            .timestamp_ms
            .cmp(&photos[b].timestamp_ms)
            .then_with(|| photos[a].id.cmp(&photos[b].id))
    });
    for (p, i) in slots.into_iter().zip(timed) {
        order[p] = i;
    }
    order
}

/// 解析 EXIF 时间 `YYYY:MM:DD HH:MM:SS`（也收 `-` / `T` 分隔）+ 亚秒 + 时区偏移为 Unix 毫秒。
/// 没有偏移时按 UTC 计——同一台相机内的先后不受影响。
pub fn parse_exif_capture_ms(
    datetime: &str,
    subsec: Option<&str>,
    offset: Option<&str>,
) -> Option<i64> {
    let d: Vec<i64> = datetime
        .trim()
        .split(|c: char| !c.is_ascii_digit())
        .filter(|x| !x.is_empty())
        .take(6)
        .map(|x| x.parse().ok())
        .collect::<Option<_>>()?;
    let [y, mo, day, h, mi, sec] = d[..] else {
        return None;
    };
    if y < 1900 || !(1..=12).contains(&mo) || !(1..=31).contains(&day) {
        return None;
    }
    // Howard Hinnant days_from_civil
    let yy = if mo <= 2 { y - 1 } else { y };
    let era = yy.div_euclid(400);
    let yoe = yy - era * 400;
    let mp = (mo + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146097 + doe - 719468;
    let mut ms = ((days * 24 + h) * 60 + mi) * 60_000 + sec * 1000;
    if let Some(sub) = subsec.map(str::trim).filter(|x| !x.is_empty()) {
        let digits: String = sub
            .chars()
            .take_while(char::is_ascii_digit)
            .take(3)
            .collect();
        if !digits.is_empty() {
            ms += digits.parse::<i64>().ok()? * 10i64.pow(3 - digits.len() as u32);
        }
    }
    if let Some(off) = offset.map(str::trim).filter(|x| x.len() >= 6) {
        let sign = if off.starts_with('-') { -1 } else { 1 };
        let oh: i64 = off.get(1..3)?.parse().ok()?;
        let om: i64 = off.get(4..6)?.parse().ok()?;
        ms -= sign * (oh * 60 + om) * 60_000;
    }
    Some(ms)
}

/// 只读文件的 EXIF 头取拍摄时间（DateTimeOriginal + SubSecTimeOriginal + OffsetTimeOriginal），
/// 不解码像素。读不到返回 None——调用方把 `timestamp_ms` 填 0，策展就按来源次序。
pub fn read_capture_time_ms(path: &std::path::Path) -> Option<i64> {
    use little_exif::exif_tag::ExifTag;
    let meta = little_exif::metadata::Metadata::new_from_path(path).ok()?;
    let text = |tag: ExifTag| {
        meta.get_tag(&tag).find_map(|t| match t {
            ExifTag::DateTimeOriginal(s)
            | ExifTag::SubSecTimeOriginal(s)
            | ExifTag::OffsetTimeOriginal(s) => Some(s.trim_end_matches('\0').to_string()),
            _ => None,
        })
    };
    let dt = text(ExifTag::DateTimeOriginal(String::new()))?;
    let sub = text(ExifTag::SubSecTimeOriginal(String::new()));
    let off = text(ExifTag::OffsetTimeOriginal(String::new()));
    parse_exif_capture_ms(&dt, sub.as_deref(), off.as_deref())
}

fn normalize_hist(h: &[f32]) -> Vec<f32> {
    let s: f32 = h.iter().map(|v| v.max(0.0)).sum();
    if s <= 0.0 {
        return vec![1.0];
    }
    h.iter().map(|v| v.max(0.0) / s).collect()
}

fn hist_dist(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().max(b.len());
    (0..n)
        .map(|i| (a.get(i).copied().unwrap_or(0.0) - b.get(i).copied().unwrap_or(0.0)).abs())
        .sum()
}

impl StoryAutoCurator {
    /// 去重连拍 → 按「开篇大景 → 细节过渡 → 色彩高潮 → 静谧收尾」选出 K 张并排序。
    pub fn curate(&self, photos: &[PhotoMeta], k: usize) -> Result<CuratedStory> {
        if photos.is_empty() || k == 0 {
            return Ok(CuratedStory::default());
        }
        // 1. 叙事时间线：有拍摄时间的按时间（同刻按 id），没有的留在来源次序的位置
        let order = story_order(photos);
        let mut rank = vec![0usize; photos.len()];
        for (r, &i) in order.iter().enumerate() {
            rank[i] = r;
        }
        let hists: Vec<Vec<f32>> = photos
            .iter()
            .map(|p| normalize_hist(&p.oklab_hist))
            .collect();
        let mut cluster = vec![usize::MAX; photos.len()];
        let mut by_group: BTreeMap<&str, usize> = BTreeMap::new();
        let mut next = 0usize;
        let mut prev: Option<usize> = None;
        for &i in &order {
            let p = &photos[i];
            let c = if let Some(g) = p.burst_group.as_deref() {
                *by_group.entry(g).or_insert_with(|| {
                    next += 1;
                    next - 1
                })
            } else if let Some(j) = prev.filter(|&j| {
                p.timestamp_ms > 0
                    && photos[j].timestamp_ms > 0
                    && p.timestamp_ms - photos[j].timestamp_ms <= self.burst_gap_ms
                    && hist_dist(&hists[i], &hists[j]) <= self.near_dup_hist_dist
            }) {
                cluster[j]
            } else {
                next += 1;
                next - 1
            };
            cluster[i] = c;
            prev = Some(i);
        }
        let mut best: BTreeMap<usize, usize> = BTreeMap::new();
        for &i in &order {
            let e = best.entry(cluster[i]).or_insert(i);
            if photos[i].sharpness > photos[*e].sharpness {
                *e = i;
            }
        }
        let mut removed = Vec::new();
        for &i in &order {
            let keep = best[&cluster[i]];
            if keep != i {
                removed.push((photos[i].id.clone(), photos[keep].id.clone()));
            }
        }
        let mut cand: Vec<usize> = best.values().copied().collect();
        let sharp_ok: Vec<usize> = cand
            .iter()
            .copied()
            .filter(|&i| photos[i].sharpness >= self.min_sharpness)
            .collect();
        if sharp_ok.len() >= k {
            cand = sharp_ok;
        }
        cand.sort_by_key(|&i| rank[i]);
        let m = cand.len();
        let feats: Vec<Feat> = cand
            .iter()
            .enumerate()
            .map(|(rank, &i)| {
                let h = &hists[i];
                let ent: f32 = -h
                    .iter()
                    .filter(|&&v| v > 0.0)
                    .map(|v| v * v.ln())
                    .sum::<f32>();
                Feat {
                    idx: i,
                    entropy: if h.len() > 1 {
                        ent / (h.len() as f32).ln()
                    } else {
                        0.0
                    },
                    colorful: if h.len() > 1 { 1.0 - h[0] } else { 0.0 },
                    edge: photos[i].edge_density.clamp(0.0, 1.0),
                    sharp: photos[i].sharpness.clamp(0.0, 1.0),
                    time_rank: if m > 1 {
                        rank as f32 / (m - 1) as f32
                    } else {
                        0.0
                    },
                    hist: h.clone(),
                }
            })
            .collect();
        let scene =
            |f: &Feat| 0.5 * f.entropy + 0.3 * (1.0 - (f.edge - 0.3).abs() / 0.7) + 0.2 * f.sharp;
        let vista = |f: &Feat| scene(f) - 0.15 * f.time_rank;
        let detail = |f: &Feat| 0.5 * f.edge + 0.2 * (1.0 - f.entropy) + 0.3 * f.sharp;
        let climax = |f: &Feat| 0.7 * f.colorful + 0.3 * f.sharp;
        let calm = |f: &Feat| 0.35 * (1.0 - f.edge) + 0.35 * (1.0 - f.colorful) + 0.3 * f.time_rank;
        let k = k.min(m);
        // 2. 角色排位：开篇第一、收尾最后、高潮约 70% 处，其余是细节过渡；
        //    连续细节超过 MAX_DETAIL_RUN 张就插一张「转场大景 / 色彩点题」（交替）换气。
        const MAX_DETAIL_RUN: usize = 3;
        let mut roles: Vec<Option<(StoryRole, bool)>> = vec![None; k];
        roles[0] = Some((StoryRole::OpeningVista, false));
        if k >= 2 {
            roles[k - 1] = Some((StoryRole::QuietClosing, false));
        }
        if k >= 3 {
            let pos = ((self.climax_position * (k - 1) as f32).round() as usize).clamp(1, k - 2);
            roles[pos] = Some((StoryRole::ColorClimax, false));
        }
        let mut run = 0;
        let mut accent = StoryRole::OpeningVista;
        for pos in 0..k {
            if roles[pos].is_some() {
                run = 0;
                continue;
            }
            if run < MAX_DETAIL_RUN {
                roles[pos] = Some((StoryRole::DetailTransition, false));
                run += 1;
                continue;
            }
            let other = |r| {
                if r == StoryRole::OpeningVista {
                    StoryRole::ColorClimax
                } else {
                    StoryRole::OpeningVista
                }
            };
            let next_role = roles.get(pos + 1).copied().flatten().map(|r| r.0);
            let r = if next_role == Some(accent) {
                other(accent)
            } else {
                accent
            };
            roles[pos] = Some((r, true));
            accent = other(r);
            run = 0;
        }
        let roles: Vec<(StoryRole, bool)> = roles.into_iter().flatten().collect();
        // 3. 挑人：主角色各取最高分；转场与细节用最大边际相关（MMR）保证颜色多样
        let mut used = vec![false; m];
        let mut chosen: Vec<usize> = Vec::new();
        let score_of = |role: StoryRole, secondary: bool, f: &Feat| match (role, secondary) {
            (StoryRole::OpeningVista, false) => vista(f),
            (StoryRole::OpeningVista, true) => scene(f),
            (StoryRole::ColorClimax, _) => climax(f),
            (StoryRole::QuietClosing, _) => calm(f),
            (StoryRole::DetailTransition, _) => detail(f),
        };
        let mut picked: Vec<Option<(usize, f32)>> = vec![None; k];
        let primary_first = [0, k - 1].into_iter().chain(
            roles
                .iter()
                .position(|r| *r == (StoryRole::ColorClimax, false)),
        );
        let rest = (0..k).filter(|p| roles[*p].1 || roles[*p].0 == StoryRole::DetailTransition);
        let mut visit: Vec<usize> = primary_first.collect();
        visit.dedup();
        // 换气位先挑（数量少、要求更专），细节最后
        let mut rest: Vec<usize> = rest.collect();
        rest.sort_by_key(|p| roles[*p].0 == StoryRole::DetailTransition);
        visit.extend(rest);
        for pos in visit {
            let (role, secondary) = roles[pos];
            let mmr = secondary || role == StoryRole::DetailTransition;
            let s = |j: usize| {
                let base = score_of(role, secondary, &feats[j]);
                if !mmr {
                    return base;
                }
                let sim = chosen
                    .iter()
                    .map(|&c| 1.0 - hist_dist(&feats[j].hist, &feats[c].hist) / 2.0)
                    .fold(0.0f32, f32::max);
                base - self.diversity_weight * sim
            };
            let Some(j) = (0..m)
                .filter(|&j| !used[j])
                .max_by(|&a, &b| s(a).total_cmp(&s(b)))
            else {
                break;
            };
            used[j] = true;
            chosen.push(j);
            picked[pos] = Some((j, score_of(role, secondary, &feats[j])));
        }
        // 同一角色的几张按时间线先后落位（feats 已按时间线排好，j 小即早）
        for key in [
            (StoryRole::DetailTransition, false),
            (StoryRole::OpeningVista, true),
            (StoryRole::ColorClimax, true),
        ] {
            let slots: Vec<usize> = (0..k).filter(|&p| roles[p] == key).collect();
            let mut items: Vec<(usize, f32)> = slots.iter().filter_map(|&p| picked[p]).collect();
            items.sort_by_key(|x| x.0);
            for (p, it) in slots.iter().zip(items) {
                picked[*p] = Some(it);
            }
        }
        let picks = picked
            .into_iter()
            .zip(roles)
            .filter_map(|(x, r)| x.map(|(j, sc)| (j, r, sc)))
            .enumerate()
            .map(|(position, (j, (role, secondary), score))| {
                let f = &feats[j];
                let reason = match (role, secondary) {
                    (StoryRole::OpeningVista, false) => format!(
                        "色彩熵 {:.2}、边缘密度 {:.2} 的开阔场景，交代环境",
                        f.entropy, f.edge
                    ),
                    (StoryRole::OpeningVista, true) => format!(
                        "色彩熵 {:.2} 的开阔画面做转场，打断连续细节、换一个场景",
                        f.entropy
                    ),
                    (StoryRole::DetailTransition, _) => format!(
                        "边缘密度 {:.2}、清晰度 {:.2} 的细节，与已选画面颜色差异大",
                        f.edge, f.sharp
                    ),
                    (StoryRole::ColorClimax, false) => format!(
                        "非中性色占比 {:.0}% 为全组最浓，放在高潮处",
                        f.colorful * 100.0
                    ),
                    (StoryRole::ColorClimax, true) => format!(
                        "非中性色占比 {:.0}% 的色彩点题，为高潮铺垫",
                        f.colorful * 100.0
                    ),
                    (StoryRole::QuietClosing, _) => format!(
                        "边缘密度 {:.2}、色彩占比 {:.0}%、时间靠后的安静画面收尾",
                        f.edge,
                        f.colorful * 100.0
                    ),
                };
                CuratedPick {
                    id: photos[f.idx].id.clone(),
                    position,
                    role,
                    score,
                    reason,
                }
            })
            .collect();
        Ok(CuratedStory {
            picks,
            removed_duplicates: removed,
            extra: Extra::new(),
        })
    }
}
