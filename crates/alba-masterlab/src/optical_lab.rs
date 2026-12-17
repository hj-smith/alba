//! 光学物理与胶片光化学实验室：三层卤化银胶片显影、合成孔径焦外、变形宽银幕拉丝炫光。
//!
//! 全部输入输出都是场景线性 Rec.2020，>1.0 的高光能量不截断。

use alba_model::{ColorDomain, Extra, ImageF32, Result};
use glam::{Mat3, Vec3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::util::{Y2020, blur_plane, expect_linear, px, value_noise};

/// 用第 94 百分位定位高光，大片亮天只在邻近暗边处成为散射源。
fn highlight_excess(
    data: &[f32],
    w: usize,
    h: usize,
    threshold: f32,
    clip_recover: f32,
) -> Vec<f32> {
    let lums: Vec<_> = data
        .par_chunks_exact(3)
        .map(|c| Y2020.dot(Vec3::from_slice(c)).max(0.))
        .collect();
    let mut samples: Vec<_> = lums
        .iter()
        .step_by((lums.len() / 65536).max(1))
        .copied()
        .collect();
    let rank = samples.len() * 94 / 100;
    let white = *samples.select_nth_unstable_by(rank, f32::total_cmp).1;
    let peak = lums.par_iter().copied().reduce(|| 0., f32::max);
    if peak < threshold * 0.8 {
        return vec![0.; lums.len()];
    }
    let clipped = (0.9..=1.05).contains(&peak) && clip_recover > 1.;
    // 稀疏点光源按其原始辐射能量处理，避免大倍率放大真实 HDR 光源。
    if white < 0.12 || peak > white * 12. {
        return lums
            .into_par_iter()
            .map(|v| {
                if clipped && v >= 0.92 * peak {
                    (v * clip_recover - threshold).max(0.)
                } else {
                    (v - threshold).max(0.)
                }
            })
            .collect();
    }
    let local = blur_plane(&lums, w, h, 9, 9, 2);
    let cut = (0.88 * white).max(threshold * 0.28);
    lums.par_iter()
        .zip(local)
        .map(|(&v, avg)| {
            let contrast = ((v - avg) / (white * 0.18)).clamp(0., 1.);
            let bright = ((v - cut) / (white * 0.16)).clamp(0., 1.);
            let edge = contrast * bright;
            // 避免在平坦天空生成大面积有色雾。
            v.min(white * 2.) * edge * 1.55 + (v - white.max(threshold)).max(0.) * contrast
        })
        .collect()
}

// ───────────────────────────── 胶片光化学 ─────────────────────────────

/// 一个感光层的 Hurter–Driffield 特征曲线：密度 D 对 log10 曝光量。
///
/// 直线部 `D = mid_density + gamma·(logH + speed_log_h)`，再用 softplus 在
/// `d_min` 处柔和成趾部、在 `d_max` 处柔和成肩部，整条曲线严格单调。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HdCurve {
    /// 片基 + 灰雾密度
    pub d_min: f32,
    /// 最大密度
    pub d_max: f32,
    /// 直线部反差 ΔD/Δlog10H
    pub gamma: f32,
    /// 趾部柔和宽度（密度单位，越大趾部越长）
    pub toe_width: f32,
    /// 肩部柔和宽度（密度单位）
    pub shoulder_width: f32,
    /// 18% 灰处的直线部密度
    pub mid_density: f32,
    /// 该层感光度偏移（log10 曝光，正值更敏感）
    pub speed_log_h: f32,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for HdCurve {
    fn default() -> Self {
        Self {
            d_min: 0.15,
            d_max: 2.4,
            gamma: 0.6,
            toe_width: 0.12,
            shoulder_width: 0.25,
            mid_density: 0.85,
            speed_log_h: 0.0,
            extra: Extra::new(),
        }
    }
}

fn softplus(z: f32) -> f32 {
    if z > 20.0 {
        z
    } else if z < -20.0 {
        z.exp()
    } else {
        z.exp().ln_1p()
    }
}

impl HdCurve {
    /// `log_h` = log10(层曝光 / 0.18)。
    pub fn density(&self, log_h: f32) -> f32 {
        let lin = self.mid_density + self.gamma * (log_h + self.speed_log_h);
        let t = self.toe_width.max(1e-4);
        let toe = self.d_min + t * softplus((lin - self.d_min) / t);
        let s = self.shoulder_width.max(1e-4);
        self.d_max - s * softplus((self.d_max - toe) / s)
    }

    /// 数值斜率 dD/dlogH。
    pub fn slope(&self, log_h: f32) -> f32 {
        let e = 1e-3;
        (self.density(log_h + e) - self.density(log_h - e)) / (2.0 * e)
    }
}

/// 一个感光层的银盐颗粒。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GrainLayer {
    /// 颗粒团尺寸（像素）
    pub size_px: f32,
    /// 中密度处颗粒起伏（密度单位）
    pub amount: f32,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for GrainLayer {
    fn default() -> Self {
        Self {
            size_px: 1.5,
            amount: 0.02,
            extra: Extra::new(),
        }
    }
}

/// 片基红橙光晕：去掉防晕层（remjet）后，强光穿透乳剂在片基背面反射回红敏层。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Halation {
    pub enabled: bool,
    /// 起晕阈值（场景线性亮度）
    pub threshold: f32,
    /// 回散光强度（相对超阈能量）
    pub strength: f32,
    /// 光晕半径（相对长边）
    pub radius_rel: f32,
    /// 光晕颜色（线性 Rec.2020，红橙）
    pub tint: [f32; 3],
    /// 显示参考输入里削平高光的还原倍数（见 [`highlight_excess`]）
    pub clip_recover: f32,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for Halation {
    fn default() -> Self {
        Self {
            enabled: false,
            threshold: 1.0,
            strength: 0.2,
            radius_rel: 0.006,
            tint: [1.0, 0.32, 0.06],
            clip_recover: 16.0,
            extra: Extra::new(),
        }
    }
}

/// 一套胶片化学配方：光谱敏感度、三层 H-D 曲线、DIR 抑制、颗粒、防晕层与放印反差。
///
/// 全部字段可被 AI 或人自由改写，就是发明一支新胶片。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FilmChemistry {
    pub name: String,
    /// 行：红/绿/蓝敏层；列：Rec.2020 R/G/B 的贡献（行和为 1 保中性）
    pub spectral_sensitivity: [[f32; 3]; 3],
    /// 红/绿/蓝敏层 H-D 曲线
    pub layers: [HdCurve; 3],
    /// DIR 抑制系数 k_ij：层 j 的显影对层 i 的抑制（对角忽略）
    pub dir_inhibition: [[f32; 3]; 3],
    /// 红/绿/蓝敏层颗粒（蓝层通常最粗）
    pub grain: [GrainLayer; 3],
    pub grain_seed: u32,
    pub halation: Halation,
    /// 放印/扫描反差：直线部输出 ∝ 曝光^print_contrast
    pub print_contrast: f32,
    /// 黑白片：三层同响应，只用绿层颗粒
    pub monochrome: bool,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for FilmChemistry {
    fn default() -> Self {
        FilmPreset::AlbaDawn200Chem.chemistry()
    }
}

fn curve(
    d_min: f32,
    d_max: f32,
    gamma: f32,
    toe: f32,
    shoulder: f32,
    mid: f32,
    speed: f32,
) -> HdCurve {
    HdCurve {
        d_min,
        d_max,
        gamma,
        toe_width: toe,
        shoulder_width: shoulder,
        mid_density: mid,
        speed_log_h: speed,
        extra: Extra::new(),
    }
}

fn grain3(sizes: [f32; 3], amounts: [f32; 3]) -> [GrainLayer; 3] {
    [0, 1, 2].map(|i| GrainLayer {
        size_px: sizes[i],
        amount: amounts[i],
        extra: Extra::new(),
    })
}

fn dir_sym(k: f32) -> [[f32; 3]; 3] {
    [[0.0, k, k * 0.6], [k, 0.0, k], [k * 0.6, k, 0.0]]
}

/// 内置胶片化学配方。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FilmPreset {
    /// 人像负片：宽容度大、肤色柔和、低饱和
    KodakPortra400Chem,
    /// 反转片：高反差、强层间抑制、浓郁饱和
    FujiVelvia50Chem,
    /// 灯光片去防晕层：日光下偏蓝、高光红晕
    CineStill800TChem,
    /// 全色黑白：粗颗粒、较高反差
    IlfordHp5Chem,
    /// 消费级暖调负片：黄金肤色、偏暖高光、中等饱和
    KodakGold200Chem,
    /// Alba 原创：高光暖、阴影微冷的晨曦交叉色
    AlbaDawn200Chem,
}

impl FilmPreset {
    pub const ALL: [FilmPreset; 6] = [
        Self::KodakPortra400Chem,
        Self::FujiVelvia50Chem,
        Self::CineStill800TChem,
        Self::IlfordHp5Chem,
        Self::KodakGold200Chem,
        Self::AlbaDawn200Chem,
    ];

    /// 按名字找预设（不区分大小写，认常用简称）。
    pub fn from_name(name: &str) -> Option<FilmPreset> {
        Some(
            match name.to_ascii_lowercase().replace([' ', '-'], "_").as_str() {
                "portra" | "portra400" | "portra_400" | "kodak_portra_400_chem" => {
                    Self::KodakPortra400Chem
                }
                "velvia" | "velvia50" | "velvia_50" | "fuji_velvia_50_chem" => {
                    Self::FujiVelvia50Chem
                }
                "cinestill" | "cinestill800t" | "cinestill_800t" | "cine_still_800t_chem" => {
                    Self::CineStill800TChem
                }
                "hp5" | "ilford" | "ilford_hp5" | "ilford_hp5_chem" => Self::IlfordHp5Chem,
                "gold" | "gold200" | "gold_200" | "kodak_gold_200_chem" => Self::KodakGold200Chem,
                "dawn" | "alba_dawn" | "alba_dawn_200_chem" => Self::AlbaDawn200Chem,
                _ => return None,
            },
        )
    }

    pub fn chemistry(self) -> FilmChemistry {
        let none = Halation::default();
        match self {
            Self::KodakPortra400Chem => FilmChemistry {
                name: "Kodak Portra 400 化学".into(),
                spectral_sensitivity: [[0.94, 0.05, 0.01], [0.09, 0.87, 0.04], [0.04, 0.12, 0.84]],
                layers: [
                    curve(0.18, 2.5, 0.61, 0.22, 0.44, 0.90, 0.0),
                    curve(0.20, 2.5, 0.59, 0.21, 0.42, 0.90, 0.0),
                    curve(0.22, 2.4, 0.58, 0.17, 0.48, 0.94, 0.0),
                ],
                dir_inhibition: dir_sym(0.06),
                grain: grain3([1.2, 1.4, 1.8], [0.016, 0.018, 0.024]),
                grain_seed: 400,
                halation: none,
                print_contrast: 0.95,
                monochrome: false,
                extra: [("print_split".into(), "portra".into())].into(),
            },
            Self::FujiVelvia50Chem => FilmChemistry {
                name: "Fuji Velvia 50 化学".into(),
                spectral_sensitivity: [[0.95, 0.05, 0.0], [0.03, 0.94, 0.03], [0.0, 0.06, 0.94]],
                layers: [
                    curve(0.10, 3.4, 1.80, 0.10, 0.18, 1.60, 0.0),
                    curve(0.10, 3.4, 1.85, 0.10, 0.18, 1.60, 0.0),
                    curve(0.12, 3.3, 1.80, 0.10, 0.18, 1.62, 0.0),
                ],
                dir_inhibition: dir_sym(0.18),
                grain: grain3([0.8, 0.9, 1.1], [0.006, 0.007, 0.009]),
                grain_seed: 50,
                halation: none,
                print_contrast: 1.3,
                monochrome: false,
                extra: Extra::new(),
            },
            Self::CineStill800TChem => FilmChemistry {
                name: "CineStill 800T 化学".into(),
                spectral_sensitivity: [[0.86, 0.12, 0.02], [0.07, 0.84, 0.09], [0.02, 0.10, 0.88]],
                layers: [
                    curve(0.20, 2.4, 0.58, 0.15, 0.28, 0.90, -0.05),
                    curve(0.20, 2.4, 0.62, 0.15, 0.28, 0.90, 0.0),
                    curve(0.24, 2.3, 0.68, 0.16, 0.28, 0.92, 0.18),
                ],
                dir_inhibition: dir_sym(0.08),
                grain: grain3([1.6, 1.9, 2.5], [0.022, 0.026, 0.034]),
                grain_seed: 800,
                halation: Halation {
                    enabled: true,
                    threshold: 0.48,
                    strength: 0.72,
                    radius_rel: 0.006,
                    tint: [1.0, 0.26, 0.04],
                    ..Halation::default()
                },
                print_contrast: 1.05,
                monochrome: false,
                extra: [("print_split".into(), "tungsten".into())].into(),
            },
            Self::IlfordHp5Chem => {
                let c = curve(0.15, 2.3, 0.62, 0.13, 0.26, 0.85, 0.0);
                FilmChemistry {
                    name: "Ilford HP5 Plus 化学".into(),
                    spectral_sensitivity: [[0.32, 0.58, 0.10]; 3],
                    layers: [c.clone(), c.clone(), c],
                    dir_inhibition: [[0.0; 3]; 3],
                    grain: grain3([2.2, 2.2, 2.2], [0.035, 0.035, 0.035]),
                    grain_seed: 5,
                    halation: none,
                    print_contrast: 1.15,
                    monochrome: true,
                    extra: Extra::new(),
                }
            }
            Self::KodakGold200Chem => FilmChemistry {
                name: "Kodak Gold 200 化学".into(),
                spectral_sensitivity: [[0.90, 0.09, 0.01], [0.05, 0.89, 0.06], [0.01, 0.08, 0.91]],
                layers: [
                    curve(0.17, 2.6, 0.70, 0.12, 0.24, 0.88, 0.0),
                    curve(0.18, 2.5, 0.66, 0.12, 0.26, 0.88, 0.0),
                    curve(0.21, 2.3, 0.58, 0.15, 0.30, 0.88, 0.0),
                ],
                dir_inhibition: dir_sym(0.12),
                grain: grain3([1.3, 1.5, 2.0], [0.018, 0.020, 0.027]),
                grain_seed: 201,
                halation: none,
                print_contrast: 1.05,
                monochrome: false,
                extra: Extra::new(),
            },
            Self::AlbaDawn200Chem => FilmChemistry {
                name: "Alba Dawn 200 化学（原创）".into(),
                spectral_sensitivity: [[0.90, 0.09, 0.01], [0.05, 0.88, 0.07], [0.02, 0.08, 0.90]],
                layers: [
                    curve(0.16, 2.6, 0.67, 0.13, 0.26, 0.86, 0.0),
                    curve(0.17, 2.5, 0.62, 0.13, 0.26, 0.86, 0.0),
                    curve(0.19, 2.4, 0.56, 0.15, 0.26, 0.86, 0.02),
                ],
                dir_inhibition: dir_sym(0.12),
                grain: grain3([1.0, 1.2, 1.6], [0.012, 0.014, 0.019]),
                grain_seed: 200,
                halation: Halation {
                    enabled: true,
                    threshold: 1.2,
                    strength: 0.12,
                    radius_rel: 0.005,
                    tint: [1.0, 0.45, 0.12],
                    ..Halation::default()
                },
                print_contrast: 1.0,
                monochrome: false,
                extra: Extra::new(),
            },
        }
    }
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn lerp_curve(a: &HdCurve, b: &HdCurve, t: f32) -> HdCurve {
    HdCurve {
        d_min: lerp(a.d_min, b.d_min, t),
        d_max: lerp(a.d_max, b.d_max, t),
        gamma: lerp(a.gamma, b.gamma, t),
        toe_width: lerp(a.toe_width, b.toe_width, t),
        shoulder_width: lerp(a.shoulder_width, b.shoulder_width, t),
        mid_density: lerp(a.mid_density, b.mid_density, t),
        speed_log_h: lerp(a.speed_log_h, b.speed_log_h, t),
        extra: a.extra.clone(),
    }
}

impl FilmChemistry {
    /// 两支胶片按 t（0 = self，1 = other）逐参数混合，发明中间态新胶片。
    pub fn blend(&self, other: &FilmChemistry, t: f32) -> FilmChemistry {
        let m3 = |a: &[[f32; 3]; 3], b: &[[f32; 3]; 3]| {
            let mut o = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    o[i][j] = lerp(a[i][j], b[i][j], t);
                }
            }
            o
        };
        FilmChemistry {
            name: format!("{} × {} ({:.0}%)", self.name, other.name, t * 100.0),
            spectral_sensitivity: m3(&self.spectral_sensitivity, &other.spectral_sensitivity),
            layers: [0, 1, 2].map(|i| lerp_curve(&self.layers[i], &other.layers[i], t)),
            dir_inhibition: m3(&self.dir_inhibition, &other.dir_inhibition),
            grain: [0, 1, 2].map(|i| GrainLayer {
                size_px: lerp(self.grain[i].size_px, other.grain[i].size_px, t),
                amount: lerp(self.grain[i].amount, other.grain[i].amount, t),
                extra: Extra::new(),
            }),
            grain_seed: self.grain_seed ^ other.grain_seed.rotate_left(7),
            halation: Halation {
                enabled: self.halation.enabled || other.halation.enabled,
                threshold: lerp(self.halation.threshold, other.halation.threshold, t),
                strength: lerp(
                    if self.halation.enabled {
                        self.halation.strength
                    } else {
                        0.0
                    },
                    if other.halation.enabled {
                        other.halation.strength
                    } else {
                        0.0
                    },
                    t,
                ),
                radius_rel: lerp(self.halation.radius_rel, other.halation.radius_rel, t),
                tint: [0, 1, 2].map(|i| lerp(self.halation.tint[i], other.halation.tint[i], t)),
                clip_recover: lerp(self.halation.clip_recover, other.halation.clip_recover, t),
                extra: Extra::new(),
            },
            print_contrast: lerp(self.print_contrast, other.print_contrast, t),
            monochrome: if t < 0.5 {
                self.monochrome
            } else {
                other.monochrome
            },
            extra: self.extra.clone(),
        }
    }

    /// DIR 显影矩阵 M = I − K（K 为非对角抑制系数）。
    pub fn dir_matrix(&self) -> Mat3 {
        self.dir_matrix_scaled(1.0)
    }

    /// 按强度 s 缩放的 DIR 矩阵 M = I − s·K。
    pub fn dir_matrix_scaled(&self, strength: f32) -> Mat3 {
        let k = &self.dir_inhibition;
        let mut rows = [0.0f32; 9];
        for i in 0..3 {
            for j in 0..3 {
                rows[i * 3 + j] = if i == j { 1.0 } else { -strength * k[i][j] };
            }
        }
        alba_color::matrix::rows(rows)
    }

    fn spectral(&self) -> Mat3 {
        let s = &self.spectral_sensitivity;
        alba_color::matrix::rows([
            s[0][0], s[0][1], s[0][2], s[1][0], s[1][1], s[1][2], s[2][0], s[2][1], s[2][2],
        ])
    }
}

/// 一个感光层的调节（乘在配方曲线上，1.0 = 不变）：给界面上每个通道的反差 / 趾部 / 肩部滑块用。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LayerTone {
    /// 直线部反差倍数
    pub gamma: f32,
    /// 趾部宽度倍数（>1 暗部更长更软）
    pub toe: f32,
    /// 肩部宽度倍数（>1 高光滚降更早更柔）
    pub shoulder: f32,
}

impl Default for LayerTone {
    fn default() -> Self {
        Self {
            gamma: 1.0,
            toe: 1.0,
            shoulder: 1.0,
        }
    }
}

/// 场景线性 Rec.2020 中的三层卤化银胶片显影。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SpectralFilmLab {
    pub chemistry: FilmChemistry,
    /// 拍摄曝光补偿（EV）
    pub exposure_ev: f32,
    pub dir_enabled: bool,
    /// DIR 层间抑制强度（0 = 无，1 = 配方原值，可连续调；>1 更夸张）
    pub dir_matrix_strength: f32,
    /// 红 / 绿 / 蓝敏层各自的反差、趾部、肩部调节
    pub layer_tone: [LayerTone; 3],
    pub grain_enabled: bool,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for SpectralFilmLab {
    fn default() -> Self {
        Self::from_preset(FilmPreset::AlbaDawn200Chem)
    }
}

impl SpectralFilmLab {
    pub fn from_preset(preset: FilmPreset) -> Self {
        Self {
            chemistry: preset.chemistry(),
            exposure_ev: 0.0,
            dir_enabled: true,
            dir_matrix_strength: 1.0,
            layer_tone: [LayerTone::default(); 3],
            grain_enabled: true,
            extra: Extra::new(),
        }
    }

    /// 单像素三层密度（不含颗粒与光晕），用于定量检验。
    pub fn layer_densities(&self, rgb: [f32; 3]) -> [f32; 3] {
        let p = Prepared::new(self);
        p.densities(Vec3::from(rgb) * 2f32.powf(self.exposure_ev))
            .to_array()
    }

    /// 显影：输入输出均为场景线性 Rec.2020，>1.0 高光保留（肩部柔和滚降）。
    pub fn develop(&self, img: &ImageF32) -> Result<ImageF32> {
        expect_linear(img, "胶片显影")?;
        let (w, h) = (img.width as usize, img.height as usize);
        let gain = 2f32.powf(self.exposure_ev);
        let mut exp: Vec<f32> = img.data.par_iter().map(|v| v * gain).collect();
        let hal = &self.chemistry.halation;
        if hal.enabled && hal.strength > 0.0 {
            add_halation(&mut exp, w, h, hal);
        }
        let p = Prepared::new(self);
        let chem = &self.chemistry;
        let split = chem.extra.get("print_split").and_then(|v| v.as_str());
        let mut out = ImageF32::new(img.width, img.height, ColorDomain::LinearRec2020);
        out.data
            .par_chunks_mut(w * 3)
            .enumerate()
            .for_each(|(y, row)| {
                for x in 0..w {
                    let mut d = p.densities(px(&exp, y * w + x));
                    if self.grain_enabled {
                        for i in 0..3 {
                            let g = &chem.grain[if chem.monochrome { 1 } else { i }];
                            if g.amount <= 0.0 {
                                continue;
                            }
                            let seed = chem
                                .grain_seed
                                .wrapping_add(if chem.monochrome { 1 } else { i as u32 } * 7919);
                            let n = value_noise(x as f32, y as f32, g.size_px.max(0.5), seed);
                            let c = &chem.layers[i];
                            let t = ((d[i] - c.d_min) / (c.d_max - c.d_min)).clamp(0.0, 1.0);
                            d[i] += g.amount * 2.0 * n * (4.0 * t * (1.0 - t)).sqrt();
                        }
                    }
                    let mut o = p.output(d);
                    // 分色由底片入射曝光驱动，保持 18% 中灰锚点及三层独立的肩趾响应。
                    let light = Y2020.dot(px(&exp, y * w + x)).max(0.);
                    let shadow = ((0.18 - light) / 0.18).clamp(0., 1.);
                    let high = (light - 0.18).max(0.) / (light + 0.12);
                    match split {
                        Some("portra") => {
                            let chroma = (px(&exp, y * w + x).max_element() - light).abs();
                            let print = ((light - 0.18).abs() + chroma)
                                / (0.055 + (light - 0.18).abs() + chroma);
                            o *= Vec3::ONE
                                + print * Vec3::new(0.70, 0.435, 0.33)
                                + Vec3::new(0.12, 0.01, -0.08) * high;
                            o += Vec3::new(0.012, 0.008, 0.005) * shadow * shadow;
                        }
                        Some("tungsten") => {
                            o *= Vec3::ONE
                                + Vec3::new(-0.35, 0.08, 0.52) * shadow
                                + Vec3::new(0.58, 0.12, -0.48) * high;
                        }
                        _ => {}
                    }
                    if chem.monochrome {
                        o = Vec3::splat(o.y);
                    }
                    row[x * 3..x * 3 + 3].copy_from_slice(&o.to_array());
                }
            });
        Ok(out)
    }
}

/// 显影前预先算好的矩阵、调节后的曲线与中灰密度。
struct Prepared {
    layers: [HdCurve; 3],
    spectral: Mat3,
    dir: Option<Mat3>,
    mid: Vec3,
    expo: f32,
}

impl Prepared {
    fn new(lab: &SpectralFilmLab) -> Self {
        let chem = &lab.chemistry;
        // 放印曝光按配方原反差定，单层调反差才会真的改变该通道的输出斜率
        let g_ref = chem.layers.iter().map(|c| c.gamma).sum::<f32>() / 3.0;
        let layers = [0, 1, 2].map(|i| {
            let t = lab.layer_tone[i];
            let c = &chem.layers[i];
            HdCurve {
                gamma: c.gamma * t.gamma,
                toe_width: c.toe_width * t.toe,
                shoulder_width: c.shoulder_width * t.shoulder,
                ..c.clone()
            }
        });
        Self {
            spectral: chem.spectral(),
            dir: (lab.dir_enabled && lab.dir_matrix_strength != 0.0)
                .then(|| chem.dir_matrix_scaled(lab.dir_matrix_strength)),
            mid: Vec3::from([0, 1, 2].map(|i| layers[i].density(0.0))),
            expo: chem.print_contrast / g_ref.max(1e-3),
            layers,
        }
    }

    fn densities(&self, rgb: Vec3) -> Vec3 {
        let e = self.spectral * rgb;
        let lh = e.to_array().map(|v| (v.max(1e-7) / 0.18).log10());
        let c = &self.layers;
        let d = Vec3::new(
            c[0].density(lh[0]),
            c[1].density(lh[1]),
            c[2].density(lh[2]),
        );
        match self.dir {
            Some(m) => {
                // 以“同一平均曝光下的中性密度”为基准：中性灰不受 DIR 影响，色差被层间抑制放大
                let mean = (lh[0] + lh[1] + lh[2]) / 3.0;
                let n = Vec3::new(c[0].density(mean), c[1].density(mean), c[2].density(mean));
                n + m * (d - n)
            }
            None => d,
        }
    }

    fn output(&self, d: Vec3) -> Vec3 {
        ((d - self.mid) * self.expo).map(|v| 0.18 * 10f32.powf(v))
    }
}

fn add_halation(exp: &mut [f32], w: usize, h: usize, hal: &Halation) {
    let excess = highlight_excess(exp, w, h, hal.threshold, hal.clip_recover);
    // 片基反射：近处一圈紧的红晕 + 外圈宽而淡的散射
    let r = ((hal.radius_rel * w.max(h) as f32).round() as usize).clamp(2, 6);
    let near = blur_plane(&excess, w, h, r, r, 3);
    let outer = (r * 11).div_ceil(3);
    let far = blur_plane(&excess, w, h, outer, outer, 3);
    let glow: Vec<f32> = near
        .par_iter()
        .zip(far.par_iter())
        .zip(&excess)
        .map(|((a, b), source)| {
            // 主晕落在明暗边界的暗侧，宽散射只保留一小部分均匀幕光。
            0.80 * (a - source).max(0.) + 0.28 * (b - source).max(0.)
        })
        .collect();
    exp.par_chunks_mut(3)
        .zip(glow.par_iter())
        .for_each(|(c, g)| {
            for i in 0..3 {
                c[i] += hal.strength * hal.tint[i] * g;
            }
        });
}

// ───────────────────────────── 合成孔径焦外 ─────────────────────────────

/// 焦外光斑形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BokehKernel {
    /// 圆形全开光圈
    #[default]
    Circular,
    /// 多边形光圈叶片
    Polygon { blades: u8 },
    /// Petzval 旋焦：光斑沿切向拉长成猫眼
    SwirlPetzval { swirl: f32 },
    /// 肥皂泡：边缘亮环（Trioplan 式过校正球差）
    SoapBubbleRing { rim: f32 },
}

/// 景深来源：深度图（任意单位，越大越远）或主体软掩码（1 = 合焦主体）。
#[derive(Debug, Clone, Copy)]
pub enum DepthSource<'a> {
    DepthMap(&'a [f32]),
    SubjectMask(&'a [f32]),
}

/// 物理薄透镜弥散圆卷积：在线性空间按每个源点的弥散圆把能量散布出去。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SyntheticApertureBokeh {
    pub kernel: BokehKernel,
    /// 合焦平面深度（深度图单位）。设了 `focus_point_xy` 时由该点的深度取代
    pub focus_depth: f32,
    /// 对焦点（归一化坐标 0…1，左上为原点）：在深度图上取该点周围的中位深度作焦平面
    pub focus_point_xy: Option<[f32; 2]>,
    /// 景深半宽：|深度 − 焦平面| 在此内完全清晰（越大景深越厚）
    pub focus_band: f32,
    /// 出焦深每单位深度对应的弥散圆半径（像素）
    pub blur_px_per_depth: f32,
    /// 最大弥散圆半径（像素）
    pub max_radius_px: f32,
    /// 多边形叶片旋转（度）
    pub blade_rotation_deg: f32,
    /// 前景遮挡：清晰前景不被身后虚化背景的光溢入
    pub occlusion: bool,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for SyntheticApertureBokeh {
    fn default() -> Self {
        Self {
            kernel: BokehKernel::Circular,
            focus_depth: 0.0,
            focus_point_xy: None,
            focus_band: 0.05,
            blur_px_per_depth: 24.0,
            max_radius_px: 12.0,
            blade_rotation_deg: 0.0,
            occlusion: true,
            extra: Extra::new(),
        }
    }
}

const LEVEL_STEP: f32 = 0.25;

impl SyntheticApertureBokeh {
    /// 某深度的弥散圆半径（像素）。
    pub fn coc_radius(&self, depth: f32) -> f32 {
        (((depth - self.focus_depth).abs() - self.focus_band).max(0.0) * self.blur_px_per_depth)
            .min(self.max_radius_px)
    }

    /// 位置无关形状在偏移 (dx, dy) 处的覆盖权重（未归一化）。
    fn shape(&self, dx: f32, dy: f32, r: f32) -> f32 {
        let d = dx.hypot(dy);
        match self.kernel {
            BokehKernel::Polygon { blades } if blades >= 3 => {
                let n = blades as f32;
                let seg = std::f32::consts::TAU / n;
                let th = dy.atan2(dx) - self.blade_rotation_deg.to_radians();
                let phi = th.rem_euclid(seg) - seg / 2.0;
                let m = d * phi.cos() / (seg / 2.0).cos();
                (r + 0.5 - m).clamp(0.0, 1.0)
            }
            BokehKernel::SoapBubbleRing { rim } => {
                let c = (r + 0.5 - d).clamp(0.0, 1.0);
                let rho = (d / (r + 0.5)).min(1.0);
                let rim = rim.clamp(0.0, 0.95);
                c * ((1.0 - rim) + 2.0 * rim * rho.powi(4))
            }
            _ => (r + 0.5 - d).clamp(0.0, 1.0),
        }
    }

    /// 实际使用的焦平面深度：有对焦点就取深度图上该点 7×7 邻域的中位深度。
    pub fn resolved_focus_depth(&self, depth: &[f32], w: usize, h: usize) -> f32 {
        let Some([fx, fy]) = self.focus_point_xy else {
            return self.focus_depth;
        };
        let cx = (fx.clamp(0.0, 1.0) * (w - 1) as f32).round() as usize;
        let cy = (fy.clamp(0.0, 1.0) * (h - 1) as f32).round() as usize;
        let mut v: Vec<f32> = (cy.saturating_sub(3)..=(cy + 3).min(h - 1))
            .flat_map(|y| (cx.saturating_sub(3)..=(cx + 3).min(w - 1)).map(move |x| (x, y)))
            .map(|(x, y)| depth[y * w + x])
            .collect();
        v.sort_by(f32::total_cmp);
        v[v.len() / 2]
    }

    /// 合成焦外。`depth` 长度须等于像素数。
    pub fn render(&self, img: &ImageF32, depth: DepthSource<'_>) -> Result<ImageF32> {
        if let (Some(_), DepthSource::DepthMap(d)) = (self.focus_point_xy, depth)
            && d.len() == (img.width * img.height) as usize
        {
            let focused = SyntheticApertureBokeh {
                focus_depth: self.resolved_focus_depth(d, img.width as usize, img.height as usize),
                focus_point_xy: None,
                ..self.clone()
            };
            return focused.render(img, depth);
        }
        expect_linear(img, "合成焦外")?;
        let (w, h) = (img.width as usize, img.height as usize);
        let plane = match depth {
            DepthSource::DepthMap(d) | DepthSource::SubjectMask(d) => d,
        };
        if plane.len() != w * h {
            return Err(alba_model::AlbaError::Decode(format!(
                "景深图 {} 像素，图像 {} 像素",
                plane.len(),
                w * h
            )));
        }
        let max_r = self.max_radius_px.max(0.0);
        let (coc, dep): (Vec<f32>, Vec<f32>) = match depth {
            DepthSource::DepthMap(d) => d.par_iter().map(|&z| (self.coc_radius(z), z)).unzip(),
            DepthSource::SubjectMask(m) => m
                .par_iter()
                .map(|&v| {
                    let z = 1.0 - v.clamp(0.0, 1.0);
                    (z * max_r, z)
                })
                .unzip(),
        };
        let swirl = match self.kernel {
            BokehKernel::SwirlPetzval { swirl } => Some(swirl.max(0.0)),
            _ => None,
        };
        let stretch_max = 1.0 + swirl.unwrap_or(0.0);
        let rad = ((max_r + 1.0) * stretch_max).ceil() as i32;
        let win = (2 * rad + 1) as usize;
        let levels = (max_r / LEVEL_STEP).ceil() as usize + 1;
        // 每级半径的归一化核表（旋焦按等面积椭圆，用圆核面积归一）
        let mut table = vec![0.0f32; levels * win * win];
        let mut norm = vec![0.0f32; levels];
        table
            .par_chunks_mut(win * win)
            .zip(norm.par_iter_mut())
            .enumerate()
            .for_each(|(l, (t, nrm))| {
                let r = l as f32 * LEVEL_STEP;
                let mut s = 0.0;
                for (k, v) in t.iter_mut().enumerate() {
                    let dx = (k % win) as f32 - rad as f32;
                    let dy = (k / win) as f32 - rad as f32;
                    *v = if swirl.is_some() {
                        (r + 0.5 - dx.hypot(dy)).clamp(0.0, 1.0)
                    } else {
                        self.shape(dx, dy, r)
                    };
                    s += *v;
                }
                *nrm = 1.0 / s.max(1e-12);
                for v in t.iter_mut() {
                    *v *= *nrm;
                }
            });
        let lvl: Vec<u16> = coc
            .par_iter()
            .map(|&r| ((r / LEVEL_STEP).round() as usize).min(levels - 1) as u16)
            .collect();
        let rgb: Vec<Vec3> = img
            .data
            .par_chunks_exact(3)
            .map(|c| Vec3::new(c[0], c[1], c[2]))
            .collect();
        let ww = win * win;
        let mut out = ImageF32::new(img.width, img.height, ColorDomain::LinearRec2020);
        let ctx = Gather {
            w,
            h,
            rad,
            occlusion: self.occlusion,
            lvl: &lvl,
            dep: &dep,
            rgb: &rgb,
        };
        match swirl {
            None => ctx.run(&mut out.data, |_, dx, dy, l| {
                table[l as usize * ww + ((rad - dy) as usize) * win + (rad - dx) as usize]
            }),
            Some(s) => {
                // 每个源点的切向 / 径向基与拉伸只算一次
                let (cx, cy) = (w as f32 / 2.0, h as f32 / 2.0);
                let half_diag = cx.hypot(cy).max(1.0);
                let frame: Vec<[f32; 5]> = (0..w * h)
                    .into_par_iter()
                    .map(|q| {
                        let ux = ((q % w) as f32 + 0.5 - cx) / half_diag;
                        let uy = ((q / w) as f32 + 0.5 - cy) / half_diag;
                        let rr = ux.hypot(uy);
                        let st = 1.0 + s * rr * rr;
                        if rr > 1e-6 {
                            [-uy / rr, ux / rr, ux / rr, uy / rr, st]
                        } else {
                            [0.0, 1.0, 1.0, 0.0, st]
                        }
                    })
                    .collect();
                ctx.run(&mut out.data, |q, dx, dy, l| {
                    let f = &frame[q];
                    let r = l as f32 * LEVEL_STEP;
                    let reach = (r + 1.0) * f[4];
                    let (ddx, ddy) = (-dx as f32, -dy as f32);
                    if ddx * ddx + ddy * ddy > reach * reach {
                        return 0.0;
                    }
                    // 源点 q 的核在接收点 p 处的取值：位移 p − q = (−dx, −dy)
                    let a = (ddx * f[0] + ddy * f[1]) / f[4];
                    let b = (ddx * f[2] + ddy * f[3]) * f[4];
                    (r + 0.5 - a.hypot(b)).clamp(0.0, 1.0) * norm[l as usize]
                })
            }
        }
        Ok(out)
    }
}

/// 焦外收集：每个接收点按窗口内源点各自的弥散圆核加权（散射即收集）。
struct Gather<'a> {
    w: usize,
    h: usize,
    rad: i32,
    occlusion: bool,
    lvl: &'a [u16],
    dep: &'a [f32],
    rgb: &'a [Vec3],
}

impl Gather<'_> {
    fn run(&self, out: &mut [f32], weight: impl Fn(usize, i32, i32, u16) -> f32 + Sync) {
        let (w, h, rad) = (self.w, self.h, self.rad);
        out.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
            let dy0 = -rad.min(y as i32);
            let dy1 = rad.min(h as i32 - 1 - y as i32);
            for x in 0..w {
                let p = y * w + x;
                let (lp, zp) = (self.lvl[p], self.dep[p]);
                let dx0 = -rad.min(x as i32);
                let dx1 = rad.min(w as i32 - 1 - x as i32);
                let n = (dx1 - dx0 + 1) as usize;
                let mut acc = Vec3::ZERO;
                let mut wsum = 0.0f32;
                for dy in dy0..=dy1 {
                    let q0 = (y as i32 + dy) as usize * w + (x as i32 + dx0) as usize;
                    let ls = &self.lvl[q0..q0 + n];
                    let zs = &self.dep[q0..q0 + n];
                    let cs = &self.rgb[q0..q0 + n];
                    for k in 0..n {
                        let mut l = ls[k];
                        // 遮挡：身后的虚化光不越过更清晰的前景
                        if self.occlusion && l > lp && zs[k] > zp + 1e-4 {
                            l = lp;
                        }
                        let wt = weight(q0 + k, dx0 + k as i32, dy, l);
                        acc += wt * cs[k];
                        wsum += wt;
                    }
                }
                let v = acc / wsum.max(1e-12);
                row[x * 3..x * 3 + 3].copy_from_slice(&v.to_array());
            }
        });
    }
}

// ───────────────────────────── 变形宽银幕炫光 ─────────────────────────────

/// 拉丝炫光色温。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FlareTint {
    /// 经典镀膜蓝青拉丝
    #[default]
    BlueCyan,
    /// 暖琥珀拉丝
    WarmAmber,
    /// 自定义线性 Rec.2020 颜色（自动归一到亮度 1）
    Custom { rgb: [f32; 3] },
}

impl FlareTint {
    /// 亮度归一化后的线性颜色。
    pub fn rgb(&self) -> Vec3 {
        let v = match self {
            Self::BlueCyan => Vec3::new(0.30, 0.72, 1.70),
            Self::WarmAmber => Vec3::new(1.55, 0.85, 0.30),
            Self::Custom { rgb } => Vec3::from(*rgb),
        };
        v / Y2020.dot(v).max(1e-6)
    }
}

/// 2× 变形宽银幕镜头的水平拉丝炫光与椭圆次级光晕。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AnamorphicFlare {
    /// 起辉阈值（场景线性亮度）
    pub threshold: f32,
    /// 拉丝能量占超阈能量的比例
    pub streak_strength: f32,
    /// 拉丝指数衰减长度（相对宽度）
    pub streak_length_rel: f32,
    pub tint: FlareTint,
    /// 次级光晕能量比例
    pub glow_strength: f32,
    /// 次级光晕垂直半径（相对长边）
    pub glow_radius_rel: f32,
    /// 变形压缩比：光晕水平半径 = 垂直 × squeeze
    pub squeeze: f32,
    /// 显示参考输入里削平高光的还原倍数：灯、太阳在 JPEG 里只剩 1.0，按此倍数还原真实亮度再起辉
    pub clip_recover: f32,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for AnamorphicFlare {
    fn default() -> Self {
        Self {
            threshold: 1.0,
            streak_strength: 0.65,
            streak_length_rel: 0.08,
            tint: FlareTint::BlueCyan,
            glow_strength: 0.12,
            glow_radius_rel: 0.01,
            squeeze: 2.0,
            clip_recover: 16.0,
            extra: Extra::new(),
        }
    }
}

impl AnamorphicFlare {
    /// 叠加炫光后的图像（阈值以下区域逐位不变）。
    pub fn apply(&self, img: &ImageF32) -> Result<ImageF32> {
        expect_linear(img, "变形炫光")?;
        let (w, h) = (img.width as usize, img.height as usize);
        let mut excess = highlight_excess(&img.data, w, h, self.threshold, self.clip_recover);
        // 光源要比四周都亮，排除天空、亮墙和单侧山脊。宽阔灯芯可保留辐射能量。
        let radius = (w.max(h) / 55).max(3);
        let lum = |x: usize, y: usize| Y2020.dot(Vec3::from_slice(&img.data[(y * w + x) * 3..]));
        excess.par_iter_mut().enumerate().for_each(|(i, e)| {
            if *e <= 0. {
                return;
            }
            let (x, y) = (i % w, i / w);
            let peak = lum(x, y);
            let mut rim = 0f32;
            for (dx, dy) in [
                (1., 0.),
                (0., 1.),
                (-1., 0.),
                (0., -1.),
                (0.707, 0.707),
                (-0.707, 0.707),
                (0.707, -0.707),
                (-0.707, -0.707),
            ] {
                let sx = (x as f32 + dx * radius as f32)
                    .round()
                    .clamp(0., (w - 1) as f32) as usize;
                let sy = (y as f32 + dy * radius as f32)
                    .round()
                    .clamp(0., (h - 1) as f32) as usize;
                rim = rim.max(lum(sx, sy));
            }
            let contrast = ((peak - rim) / peak.max(0.001) - 0.12).clamp(0., 0.5) * 2.;
            *e *= contrast * contrast * (3. - 2. * contrast);
        });
        if excess.iter().all(|&e| e == 0.0) {
            return Ok(img.clone());
        }
        // 水平双向指数核：k(x) = (1−a)/(1+a)·a^|x|，和为 1
        let len = (self.streak_length_rel * w as f32).max(1.0);
        let a = (-1.0 / len).exp();
        let k = (1.0 - a) / (1.0 + a);
        let mut streak = vec![0.0f32; w * h];
        streak
            .par_chunks_mut(w)
            .zip(excess.par_chunks(w))
            .for_each(|(o, e)| {
                let mut fwd = 0.0f64;
                let mut f = vec![0.0f64; w];
                for x in 0..w {
                    fwd = e[x] as f64 + a as f64 * fwd;
                    f[x] = fwd;
                }
                let mut bwd = 0.0f64;
                for x in (0..w).rev() {
                    bwd = e[x] as f64 + a as f64 * bwd;
                    o[x] = ((f[x] + bwd - e[x] as f64) * k as f64) as f32;
                }
            });
        // 垂直 [¼ ½ ¼] 抗锯齿（能量守恒）
        let streak: Vec<f32> = (0..h)
            .into_par_iter()
            .flat_map_iter(|y| {
                let up = y.saturating_sub(1);
                let dn = (y + 1).min(h - 1);
                let s = &streak;
                (0..w)
                    .map(move |x| 0.25 * s[up * w + x] + 0.5 * s[y * w + x] + 0.25 * s[dn * w + x])
            })
            .collect();
        // 大画幅额外用三次盒式卷积近似高斯羽化。横向指数核与垂直核共同限制光带范围。
        let feather = w.min(h) / 520;
        let streak = if feather > 0 {
            blur_plane(&streak, w, h, feather, feather, 3)
        } else {
            streak
        };
        // 次级椭圆光晕：用光源自身颜色
        let ry = ((self.glow_radius_rel * w.max(h) as f32).round() as usize).max(1);
        let rx = ((ry as f32 * self.squeeze.max(1.0)).round() as usize).max(1);
        let glow: Vec<Vec<f32>> = (0..3)
            .map(|c| {
                let ch: Vec<f32> = img
                    .data
                    .par_chunks(3)
                    .zip(excess.par_iter())
                    .map(|(p, &e)| {
                        let y = Y2020.dot(Vec3::new(p[0], p[1], p[2]));
                        if y > 0.0 { p[c] * e / y } else { 0.0 }
                    })
                    .collect();
                blur_plane(&ch, w, h, rx, ry, 3)
            })
            .collect();
        let tint = self.tint.rgb();
        let mut out = img.clone();
        out.data.par_chunks_mut(3).enumerate().for_each(|(i, c)| {
            for ch in 0..3 {
                c[ch] +=
                    self.streak_strength * tint[ch] * streak[i] + self.glow_strength * glow[ch][i];
            }
        });
        Ok(out)
    }
}
