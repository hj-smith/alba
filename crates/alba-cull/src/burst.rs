//! 极速连拍分组：时间间隔 + 焦段分段 + 64-bit dHash 汉明距离聚类，
//! 自动为每个连拍簇标记综合最佳推荐帧。

use alba_model::{CullPick, CullReport};

use crate::preview::{ExifSummary, RgbFrame};

/// 连拍聚类参数配置。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BurstClusterConfig {
    /// 相邻帧归入同一连拍簇的最大时间间隔（秒）
    pub max_time_gap_s: f64,
    /// 同簇焦段允许的最大相对差异（0.15 表示 ±15%）
    pub max_focal_rel_diff: f32,
    /// 同簇 64-bit dHash 允许的最大汉明距离（0…64）
    pub max_dhash_distance: u32,
}

impl Default for BurstClusterConfig {
    fn default() -> Self {
        Self {
            max_time_gap_s: 3.5,
            max_focal_rel_diff: 0.15,
            max_dhash_distance: 10,
        }
    }
}

/// 参与连拍分组的单张照片摘要条目。
#[derive(Debug, Clone)]
pub struct CullItem {
    pub label: String,
    pub exif: ExifSummary,
    pub dhash: u64,
    pub report: CullReport,
}

/// 聚类产出的一个连拍簇。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BurstCluster {
    pub group_id: String,
    /// 组内条目在输入切片中的索引
    pub member_indices: Vec<usize>,
    /// 自动推荐的综合最佳帧索引
    pub best_index: usize,
}

/// 计算图像的 64-bit 水平差分感知哈希（dHash，9×8 亮度网格）。
pub fn compute_dhash_64(frame: &RgbFrame) -> u64 {
    if frame.width == 0 || frame.height == 0 {
        return 0;
    }
    const W: usize = 9;
    const H: usize = 8;
    let mut grid = [0.0f32; W * H];
    let sw = frame.width as usize;
    let sh = frame.height as usize;

    // 面积平均采样到 9×8 网格，抗高频噪点且极快
    for gy in 0..H {
        let y0 = gy * sh / H;
        let y1 = ((gy + 1) * sh / H).max(y0 + 1).min(sh);
        for gx in 0..W {
            let x0 = gx * sw / W;
            let x1 = ((gx + 1) * sw / W).max(x0 + 1).min(sw);
            let mut sum = 0.0f32;
            let mut cnt = 0u32;
            let step_y = ((y1 - y0) / 8).max(1);
            let step_x = ((x1 - x0) / 8).max(1);
            let mut y = y0;
            while y < y1 {
                let row = y * sw;
                let mut x = x0;
                while x < x1 {
                    let i = (row + x) * 3;
                    sum += 0.2126 * f32::from(frame.rgb[i])
                        + 0.7152 * f32::from(frame.rgb[i + 1])
                        + 0.0722 * f32::from(frame.rgb[i + 2]);
                    cnt += 1;
                    x += step_x;
                }
                y += step_y;
            }
            grid[gy * W + gx] = if cnt > 0 { sum / cnt as f32 } else { 0.0 };
        }
    }

    let mut hash = 0u64;
    let mut bit = 0u32;
    for gy in 0..H {
        let base = gy * W;
        for gx in 0..8 {
            if grid[base + gx] > grid[base + gx + 1] {
                hash |= 1u64 << bit;
            }
            bit += 1;
        }
    }
    hash
}

/// 64-bit dHash 汉明距离（0…64）。
#[inline]
pub fn hamming_distance(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

fn focal_compatible(a: Option<f32>, b: Option<f32>, max_rel_diff: f32) -> bool {
    match (a, b) {
        (Some(fa), Some(fb)) if fa > 0.0 && fb > 0.0 => {
            let denom = fa.max(fb);
            ((fa - fb).abs() / denom) <= max_rel_diff
        }
        _ => true,
    }
}

pub(crate) fn histogram(frame: &RgbFrame) -> [f32; 16] {
    let mut bins = [0.; 16];
    let mut total = 0f32;
    for p in frame.rgb.as_chunks::<3>().0.iter().step_by(13) {
        let luma = (54 * p[0] as usize + 183 * p[1] as usize + 19 * p[2] as usize) >> 12;
        bins[luma] += 1.;
        total += 1.;
    }
    bins.map(|n| n / total.max(1.))
}

fn histogram_of(item: &CullItem) -> Option<[f32; 16]> {
    serde_json::from_value(item.report.extra.get("luma_histogram")?.clone()).ok()
}

/// 对一批照片按拍摄时间、焦段与 dHash 聚出连拍簇，并回写 `burst_group` 与最佳推荐帧 `CullPick::Pick`。
pub fn cluster_bursts(items: &mut [CullItem], config: &BurstClusterConfig) -> Vec<BurstCluster> {
    if items.is_empty() {
        return Vec::new();
    }

    // 按拍摄时间排序索引（无时间时保持原序）
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by(
        |&i, &j| match (items[i].exif.capture_time_s, items[j].exif.capture_time_s) {
            (Some(ti), Some(tj)) => ti.total_cmp(&tj).then_with(|| i.cmp(&j)),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => i.cmp(&j),
        },
    );

    // 先硬切时间窗，视觉检索不可回溯至上一个时间窗。
    let hist: Vec<_> = items.iter().map(histogram_of).collect();
    let mut raw_groups: Vec<Vec<usize>> = Vec::new();
    for item in items.iter_mut() {
        item.report.burst_group = None;
        item.report.notes.retain(|n| n != "连拍综合最佳推荐帧");
        if item.report.pick == CullPick::Pick {
            item.report.pick = CullPick::Unrated;
        }
    }
    for window in order.chunk_by(|&i, &j| {
        match (items[i].exif.capture_time_s, items[j].exif.capture_time_s) {
            (Some(a), Some(b)) => b - a <= 10.,
            (None, None) => true,
            _ => false,
        }
    }) {
        let start = raw_groups.len();
        for &idx in window {
            let cur = &items[idx];
            let group = raw_groups[start..].iter_mut().rev().find(|g| {
                let anchor = g[0];
                let other = &items[anchor];
                let near = items[*g.last().unwrap()]
                    .exif
                    .capture_time_s
                    .zip(cur.exif.capture_time_s)
                    .is_some_and(|(a, b)| b - a <= config.max_time_gap_s);
                let dist = hamming_distance(other.dhash, cur.dhash);
                focal_compatible(
                    other.exif.focal_length_mm,
                    cur.exif.focal_length_mm,
                    config.max_focal_rel_diff,
                ) && (dist <= config.max_dhash_distance
                    || (near && dist <= 24)
                    || hist[anchor].zip(hist[idx]).is_some_and(|(a, b)| {
                        a.iter().zip(b).map(|(x, y)| x.min(y)).sum::<f32>() >= 0.90
                    }))
            });
            if let Some(group) = group {
                group.push(idx)
            } else {
                raw_groups.push(vec![idx])
            }
        }
    }

    let mut clusters = Vec::new();
    let mut group_seq = 1usize;

    for members in raw_groups {
        if members.len() < 2 {
            continue;
        }
        let group_id = format!("burst_{group_seq:03}");
        group_seq += 1;

        let best_index = *members
            .iter()
            .max_by(|&&a, &&b| {
                let ra = &items[a].report;
                let rb = &items[b].report;
                (ra.pick != CullPick::Reject)
                    .cmp(&(rb.pick != CullPick::Reject))
                    .then_with(|| ra.score.total_cmp(&rb.score))
                    .then_with(|| ra.sharpness_focus.total_cmp(&rb.sharpness_focus))
            })
            .expect("连拍簇至少 2 帧");

        for &idx in &members {
            let report = &mut items[idx].report;
            report.burst_group = Some(group_id.clone());
            if idx == best_index && report.pick != CullPick::Reject {
                report.pick = CullPick::Pick;
                if !report.notes.iter().any(|n| n.contains("连拍综合最佳")) {
                    report.notes.push("连拍综合最佳推荐帧".into());
                }
            }
        }

        clusters.push(BurstCluster {
            group_id,
            member_indices: members,
            best_index,
        });
    }

    clusters
}
