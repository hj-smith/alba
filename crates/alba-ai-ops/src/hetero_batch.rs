//! 千图千面：每张图独立测量，从一组明亮、克制的画廊级风格原型里按场景适配度挑选，
//! 同批内尽量不重复；配方主体是真实的全局滑块（曝光、影调、HSL、色彩分级），AiProgram 只做轻微的光色点缀。
//! 输入顺序决定报告顺序，调度顺序不影响配方。
use super::*;
use alba_model::{ColorGrading, GlobalWhiteboxParams, GradeWheel, HslBand};
use std::time::Instant;

/// 分位为 OkLab L 的 5%、50%、95%，动态范围按线性亮度记录为 EV。
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PhotoFingerprint {
    /// 相机记录的当地小时。缺失时只按图像统计选风格。
    pub capture_hour: Option<u8>,
    pub quantiles: [f32; 3],
    pub range_ev: f32,
    pub mean_lab: [f32; 3],
    pub warm_fraction: f32,
    /// 中亮度、低纹理、暖肤色色度范围的采样占比。
    pub skin_fraction: f32,
    pub cool_fraction: f32,
    pub dominant_hue: f32,
    pub edge_density: f32,
    pub shadows: f32,
    pub highlights: f32,
}
impl PhotoFingerprint {
    /// 在约 16k 个分层采样点上统计，色相直方图按彩度加权。
    pub fn extract(i: &ImageF32) -> Result<Self> {
        check(i)?;
        let (w, h) = dims(i);
        let step = ((w * h) as f32 / 16384.).sqrt().ceil().max(1.) as usize;
        let mut ls = Vec::new();
        let mut ys = Vec::new();
        let mut hist = [0.; 36];
        let mut sum = Vec3::ZERO;
        let mut f = Self::default();
        for y in (0..h).step_by(step) {
            for x in (0..w).step_by(step) {
                let k = y * w + x;
                let p = px(i, k);
                let l = to_lab(p);
                let t = matrix::polar(l);
                ls.push(l.x);
                ys.push(lum(p));
                sum += l;
                let hue = t.z.rem_euclid(std::f32::consts::TAU);
                hist[(hue * 36. / std::f32::consts::TAU) as usize % 36] += t.y;
                if l.z > 0.015 {
                    f.warm_fraction += 1.
                }
                if l.z < -0.015 {
                    f.cool_fraction += 1.
                }
                if l.x < 0.32 {
                    f.shadows += 1.
                }
                if l.x > 0.86 {
                    f.highlights += 1.
                }
                let edge = |d, e| (lum(px(i, offset(k, w, h, d, e))) - lum(p)).abs();
                let gradient = edge(1, 0) + edge(0, 1);
                if (0.5..0.88).contains(&l.x)
                    && (0.035..0.145).contains(&t.y)
                    && (25.0..62.0).contains(&hue.to_degrees())
                    && gradient < 0.012
                {
                    f.skin_fraction += 1.;
                }
                if gradient > 0.012 + 0.08 * lum(p).abs() {
                    f.edge_density += 1.
                }
            }
        }
        let n = ls.len();
        let inv = 1. / n as f32;
        ls.sort_unstable_by(f32::total_cmp);
        ys.sort_unstable_by(f32::total_cmp);
        f.quantiles = [5, 50, 95].map(|q| ls[n * q / 100]);
        f.range_ev = (ys[n * 99 / 100].max(1e-5) / ys[n / 100].max(1e-5)).log2();
        f.mean_lab = (sum * inv).to_array();
        f.dominant_hue = (hist
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .expect("36 个色相箱")
            .0 as f32
            + 0.5)
            * std::f32::consts::TAU
            / 36.;
        f.skin_fraction *= inv;
        f.warm_fraction *= inv;
        f.cool_fraction *= inv;
        f.shadows *= inv;
        f.highlights *= inv;
        f.edge_density *= inv;
        Ok(f)
    }
}
/// 用户偏好均以 -1..1 表示，正值偏暖、偏硬、偏浓。
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TasteBias {
    pub warmth: f32,
    pub contrast: f32,
    pub atmosphere: f32,
}

/// 风格原型。全部是明亮、干净、可直接交付的画廊级观感：不压暗、不偏紫、不加重暗角。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StyleArchetype {
    /// 多样性为零时整批共用的明亮中性基调。
    #[default]
    UnifiedBase,
    AiryMorning,
    WarmFilm,
    FreshJapanese,
    CleanCommercial,
    SoftPortrait,
    CrispLandscape,
    CreamyVintage,
    CoolMinimal,
    GoldenHour,
    NightClarity,
}

/// 原型的滑块"性格"：在场景自适应曝光之上叠加。滑块单位与显影管线一致（−100…100，曝光为 EV）。
struct Look {
    kind: StyleArchetype,
    name: &'static str,
    exposure: f32,
    contrast: f32,
    highlights: f32,
    shadows: f32,
    whites: f32,
    blacks: f32,
    texture: f32,
    clarity: f32,
    dehaze: f32,
    vibrance: f32,
    saturation: f32,
    /// (扇区, 色相偏移°, 彩度, 明度)，扇区：红 0、橙 1、黄 2、绿 3、青 4、蓝 5、紫 6、品 7
    hsl: &'static [(usize, f32, f32, f32)],
    /// 阴影 / 中间调 / 高光 / 全局色轮（色相°, 彩度 0…100）
    wheels: [(f32, f32); 4],
    /// AiProgram 点缀：OkLab b 偏移、相对饱和度、黑柔量、中频塑形增益
    field_temp: f32,
    field_sat: f32,
    bloom: f32,
    sculpt: f32,
}

const LOOKS: [Look; 11] = [
    Look {
        kind: StyleArchetype::UnifiedBase,
        name: "统一基调",
        exposure: 0.15,
        contrast: 4.,
        highlights: -25.,
        shadows: 20.,
        whites: 8.,
        blacks: -2.,
        texture: 0.,
        clarity: 0.,
        dehaze: 0.,
        vibrance: 10.,
        saturation: 0.,
        hsl: &[],
        wheels: [(0., 0.); 4],
        field_temp: 0.,
        field_sat: 0.,
        bloom: 0.,
        sculpt: 0.,
    },
    Look {
        kind: StyleArchetype::AiryMorning,
        name: "通透晨光",
        exposure: 0.3,
        contrast: -6.,
        highlights: -28.,
        shadows: 26.,
        whites: 12.,
        blacks: -2.,
        texture: 0.,
        clarity: 4.,
        dehaze: 4.,
        vibrance: 16.,
        saturation: -4.,
        hsl: &[(5, 0., 4., 6.), (3, 4., -8., 3.)],
        wheels: [(205., 4.), (0., 0.), (55., 5.), (0., 0.)],
        field_temp: -0.004,
        field_sat: 0.03,
        bloom: 0.,
        sculpt: 0.,
    },
    Look {
        kind: StyleArchetype::WarmFilm,
        name: "胶片暖阳",
        exposure: 0.18,
        contrast: 8.,
        highlights: -32.,
        shadows: 18.,
        whites: 4.,
        blacks: 5.,
        texture: 0.,
        clarity: -2.,
        dehaze: 0.,
        vibrance: 8.,
        saturation: -6.,
        hsl: &[(1, -3., 4., 6.), (3, 10., -14., 0.), (5, -6., -10., 4.)],
        wheels: [(195., 8.), (40., 3.), (48., 12.), (0., 0.)],
        field_temp: 0.011,
        field_sat: -0.02,
        bloom: 0.05,
        sculpt: 0.,
    },
    Look {
        kind: StyleArchetype::FreshJapanese,
        name: "清新日系",
        exposure: 0.45,
        contrast: -14.,
        highlights: -22.,
        shadows: 30.,
        whites: 10.,
        blacks: 6.,
        texture: -4.,
        clarity: -6.,
        dehaze: 0.,
        vibrance: -4.,
        saturation: -12.,
        hsl: &[(3, 12., -16., 6.), (5, -4., -12., 8.), (1, 0., -6., 8.)],
        wheels: [(190., 6.), (0., 0.), (185., 4.), (0., 0.)],
        field_temp: -0.009,
        field_sat: -0.04,
        bloom: 0.04,
        sculpt: 0.,
    },
    Look {
        kind: StyleArchetype::CleanCommercial,
        name: "明亮商业",
        exposure: 0.22,
        contrast: 12.,
        highlights: -36.,
        shadows: 22.,
        whites: 14.,
        blacks: -5.,
        texture: 6.,
        clarity: 8.,
        dehaze: 3.,
        vibrance: 14.,
        saturation: 2.,
        hsl: &[(1, 0., 0., 4.), (5, 0., 6., -2.)],
        wheels: [(0., 0.); 4],
        field_temp: 0.,
        field_sat: 0.04,
        bloom: 0.,
        sculpt: 0.08,
    },
    Look {
        kind: StyleArchetype::SoftPortrait,
        name: "柔光人像",
        exposure: 0.3,
        contrast: -8.,
        highlights: -24.,
        shadows: 24.,
        whites: 6.,
        blacks: 0.,
        texture: -12.,
        clarity: -8.,
        dehaze: 0.,
        vibrance: 6.,
        saturation: -6.,
        hsl: &[(1, 2., -8., 10.), (0, 0., -6., 4.), (3, 6., -10., 2.)],
        wheels: [(30., 3.), (0., 0.), (40., 6.), (0., 0.)],
        field_temp: 0.004,
        field_sat: -0.02,
        bloom: 0.07,
        sculpt: 0.,
    },
    Look {
        kind: StyleArchetype::CrispLandscape,
        name: "清澈风光",
        exposure: 0.1,
        contrast: 14.,
        highlights: -42.,
        shadows: 30.,
        whites: 10.,
        blacks: -8.,
        texture: 10.,
        clarity: 12.,
        dehaze: 10.,
        vibrance: 22.,
        saturation: 4.,
        hsl: &[(5, -4., 10., -4.), (4, 0., 8., 0.), (3, -6., 6., 2.)],
        wheels: [(0., 0.); 4],
        field_temp: 0.,
        field_sat: 0.05,
        bloom: 0.,
        sculpt: 0.12,
    },
    Look {
        kind: StyleArchetype::CreamyVintage,
        name: "奶油复古",
        exposure: 0.22,
        contrast: -10.,
        highlights: -20.,
        shadows: 16.,
        whites: -4.,
        blacks: 12.,
        texture: 0.,
        clarity: -4.,
        dehaze: 0.,
        vibrance: -10.,
        saturation: -14.,
        hsl: &[(3, 14., -18., 4.), (5, -8., -14., 6.), (2, -4., -6., 6.)],
        wheels: [(45., 4.), (40., 3.), (50., 8.), (48., 4.)],
        field_temp: 0.006,
        field_sat: -0.05,
        bloom: 0.05,
        sculpt: 0.,
    },
    Look {
        kind: StyleArchetype::CoolMinimal,
        name: "冷调极简",
        exposure: 0.35,
        contrast: 6.,
        highlights: -18.,
        shadows: 16.,
        whites: 12.,
        blacks: -2.,
        texture: 2.,
        clarity: 2.,
        dehaze: 2.,
        vibrance: -8.,
        saturation: -20.,
        hsl: &[(1, 0., -10., 4.), (5, -4., -6., 6.)],
        wheels: [(215., 6.), (0., 0.), (200., 4.), (0., 0.)],
        field_temp: -0.011,
        field_sat: -0.05,
        bloom: 0.,
        sculpt: 0.04,
    },
    Look {
        kind: StyleArchetype::GoldenHour,
        name: "金色时刻",
        exposure: 0.12,
        contrast: 6.,
        highlights: -38.,
        shadows: 22.,
        whites: 6.,
        blacks: -2.,
        texture: 0.,
        clarity: 2.,
        dehaze: 0.,
        vibrance: 16.,
        saturation: 0.,
        hsl: &[(1, -2., 8., 6.), (2, -6., 6., 4.), (5, 0., -8., 0.)],
        wheels: [(35., 4.), (42., 6.), (50., 16.), (0., 0.)],
        field_temp: 0.015,
        field_sat: 0.02,
        bloom: 0.08,
        sculpt: 0.,
    },
    Look {
        kind: StyleArchetype::NightClarity,
        name: "夜色通透",
        exposure: 0.55,
        contrast: 6.,
        highlights: -34.,
        shadows: 34.,
        whites: 6.,
        blacks: -4.,
        texture: 4.,
        clarity: 6.,
        dehaze: 6.,
        vibrance: 12.,
        saturation: -2.,
        hsl: &[(1, 0., 6., 4.), (5, 0., -4., 4.)],
        wheels: [(210., 4.), (0., 0.), (40., 8.), (0., 0.)],
        field_temp: 0.,
        field_sat: 0.02,
        bloom: 0.06,
        sculpt: 0.06,
    },
];

impl StyleArchetype {
    fn look(self) -> &'static Look {
        LOOKS
            .iter()
            .find(|l| l.kind == self)
            .expect("每个原型都有滑块表")
    }
    /// 中文名（用于成片标签与报告）。
    pub fn label(self) -> &'static str {
        self.look().name
    }
    /// 参与挑选的全部原型（不含统一基调）。
    pub fn all() -> [StyleArchetype; 10] {
        [
            Self::AiryMorning,
            Self::WarmFilm,
            Self::FreshJapanese,
            Self::CleanCommercial,
            Self::SoftPortrait,
            Self::CrispLandscape,
            Self::CreamyVintage,
            Self::CoolMinimal,
            Self::GoldenHour,
            Self::NightClarity,
        ]
    }
    /// 场景适配度（越大越合适），只看照片本身的光与色。
    fn suitability(self, f: &PhotoFingerprint) -> f32 {
        let [lo, mid, hi] = f.quantiles;
        let warm = f.warm_fraction - f.cool_fraction;
        let night = (f.shadows - 0.45).max(0.) * 2. + (0.35 - mid).max(0.) * 2.;
        let backlit = (hi - lo - 0.55).max(0.) + f.highlights * 1.5;
        let texture = f.edge_density;
        let flat = (0.35 - (hi - lo)).max(0.);
        let bright = (mid - 0.55).max(0.);
        let skin = {
            // 橙色主色（约 40–70°）且中等亮度
            let hd = f.dominant_hue.to_degrees();
            if (30.0..75.0).contains(&hd) && (0.45..0.8).contains(&mid) {
                0.4
            } else {
                0.
            }
        };
        0.3 + match self {
            Self::UnifiedBase => 0.,
            Self::AiryMorning => 0.25 * bright + 0.2 * (f.cool_fraction) + 0.1 * flat,
            Self::WarmFilm => 0.3 * warm.max(0.) + 0.15 * texture,
            Self::FreshJapanese => 0.3 * bright + 0.25 * flat + 0.1 * f.cool_fraction,
            Self::CleanCommercial => 0.25 * texture + 0.1 * (1. - f.shadows),
            Self::SoftPortrait => skin + 0.1 * flat,
            Self::CrispLandscape => {
                0.45 * texture + 0.15 * f.cool_fraction + 0.1 * (f.range_ev / 10.).min(1.)
            }
            Self::CreamyVintage => 0.2 * warm.max(0.) + 0.2 * flat,
            Self::CoolMinimal => 0.35 * f.cool_fraction + 0.2 * flat + 0.1 * bright,
            Self::GoldenHour => 0.5 * backlit * (0.5 + warm.max(0.)) + 0.25 * warm.max(0.),
            Self::NightClarity => 1.2 * night,
        }
    }
}

/// 人可读的调色意图与机器可执行配方：`global` 写进配方的全局滑块，`program` 是附加的 AiProgram。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StylePlan {
    pub intent: String,
    #[serde(default)]
    pub archetype: StyleArchetype,
    /// 全局白盒滑块（曝光、影调、HSL、色彩分级）。宿主把它写进 `recipe.global` 再走显影管线。
    #[serde(default)]
    pub global: GlobalWhiteboxParams,
    pub program: AiProgram,
}
/// 多样性为零时整批共用统一基调，为一时每张按场景挑选并尽量不重复。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HeterogeneousStylePlanner {
    pub taste: TasteBias,
    pub diversity: f32,
}
impl HeterogeneousStylePlanner {
    /// 整批规划，重复调用可重现。
    pub fn plan(&self, photos: &[PhotoFingerprint]) -> Vec<StylePlan> {
        let mut history = Vec::with_capacity(photos.len());
        photos
            .iter()
            .enumerate()
            .map(|(j, f)| {
                let p = self.plan_single(j, f, &history);
                history.push(p.archetype);
                p
            })
            .collect()
    }

    /// 流式规划一张：`history` 是此前已选的原型（用来避免重复）。
    pub fn plan_single(
        &self,
        index: usize,
        f: &PhotoFingerprint,
        history: &[StyleArchetype],
    ) -> StylePlan {
        let d = self.diversity.clamp(0., 1.);
        let kind = if d == 0. {
            StyleArchetype::UnifiedBase
        } else {
            // 适配度减去复用惩罚；最近用过的罚得更重。多样性越高惩罚越大。
            let all = StyleArchetype::all();
            let tie = |k: usize| ((index * 7 + k * 13) % all.len()) as f32 * 1e-4;
            *all.iter()
                .enumerate()
                .filter(|(_, style)| match style {
                    StyleArchetype::GoldenHour => {
                        f.capture_hour.is_none_or(|h| !(10..=15).contains(&h))
                            && f.warm_fraction > f.cool_fraction + 0.12
                            && f.mean_lab[2] > 0.025
                            && f.highlights < 0.45
                    }
                    StyleArchetype::CleanCommercial => {
                        f.quantiles[1] > 0.61 && f.shadows < 0.14 && f.range_ev < 5.5
                    }
                    StyleArchetype::AiryMorning => {
                        f.capture_hour.is_none_or(|h| h < 11) && f.quantiles[1] > 0.48
                    }
                    StyleArchetype::CreamyVintage | StyleArchetype::FreshJapanese => {
                        f.highlights < 0.18 && f.range_ev < 6.
                    }
                    StyleArchetype::NightClarity => {
                        f.shadows >= 0.35 && f.quantiles[1] < 0.43 && f.highlights < 0.12
                    }
                    StyleArchetype::SoftPortrait => {
                        f.skin_fraction >= 0.12 && f.edge_density < 0.25
                    }
                    _ => true,
                })
                .max_by(|(ka, a), (kb, b)| {
                    let score = |k: usize, s: &StyleArchetype| {
                        let uses: f32 = history
                            .iter()
                            .rev()
                            .enumerate()
                            .filter(|(_, h)| *h == s)
                            .map(|(age, _)| 1. / (1. + 0.1 * age as f32))
                            .sum();
                        s.suitability(f) - (d * uses * 0.14).min(0.16) + tie(k)
                    };
                    score(*ka, a).total_cmp(&score(*kb, b))
                })
                .expect("原型表非空")
                .1
        };
        let look = kind.look();
        StylePlan {
            intent: look.name.into(),
            archetype: kind,
            global: self.sliders(look, f, d),
            program: self.program(look, f, d, index),
        }
    }

    fn sliders(&self, look: &Look, f: &PhotoFingerprint, d: f32) -> GlobalWhiteboxParams {
        let [lo, mid, hi] = f.quantiles;
        // 场景自适应曝光：中位亮度拉向 OkLab L 0.56（≈ 18% 灰）。偏暗的补六成；
        // 本来就亮的（雪景、高调）只轻轻回拉，不把雪压灰；夜景最多补 0.8 EV，保留夜色
        let raw_ev = 3. * (0.56 / mid.max(0.05)).log2();
        let auto_ev = if raw_ev < 0. {
            (raw_ev * 0.25).max(-0.4)
        } else if look.kind == StyleArchetype::NightClarity {
            (raw_ev * 0.6).min(0.8)
        } else {
            (raw_ev * 0.6).min(1.4)
        };
        let t = &self.taste;
        // 多样性介于 0 和 1 之间：在统一基调与所选原型之间线性混合
        let base = &LOOKS[0];
        let s = |get: fn(&Look) -> f32| get(look) * d + get(base) * (1. - d);
        let mut g = GlobalWhiteboxParams {
            exposure_ev: (auto_ev + s(|l| l.exposure)).clamp(-0.09, 2.),
            contrast: s(|l| l.contrast) + 15. * t.contrast,
            // 大光比画面多压高光、多提阴影
            highlights: s(|l| l.highlights) - 60. * (hi - 0.85).max(0.),
            shadows: s(|l| l.shadows) + 80. * (0.12 - lo).max(0.),
            whites: s(|l| l.whites),
            // 黑场只做小幅调整：原片黑够深就保持
            blacks: s(|l| l.blacks).clamp(-10., 14.),
            texture: s(|l| l.texture),
            clarity: s(|l| l.clarity),
            dehaze: s(|l| l.dehaze),
            vibrance: s(|l| l.vibrance) + 12. * t.atmosphere,
            saturation: (s(|l| l.saturation) + 6. * t.atmosphere).clamp(-30., 15.),
            ..Default::default()
        };
        for &(band, hue, chroma, light) in look.hsl {
            g.hsl[band] = HslBand {
                hue_shift_deg: hue * d,
                chroma: chroma * d,
                lightness: light * d,
                ..Default::default()
            };
        }
        let wheel = |(hue, chroma): (f32, f32)| GradeWheel {
            hue_deg: hue,
            chroma: chroma * d,
            ..Default::default()
        };
        let mut cg = ColorGrading {
            shadows: wheel(look.wheels[0]),
            midtones: wheel(look.wheels[1]),
            highlights: wheel(look.wheels[2]),
            global: wheel(look.wheels[3]),
            ..Default::default()
        };
        // 用户偏暖 / 偏冷：全局色轮往暖橙或冷青推
        if t.warmth.abs() > 1e-3 {
            let hue = if t.warmth > 0. { 50. } else { 210. };
            let add = 10. * t.warmth.abs();
            if cg.global.chroma < 1e-3 {
                cg.global.hue_deg = hue;
            }
            cg.global.chroma += add;
        }
        g.color_grading = cg;
        g
    }

    fn program(&self, look: &Look, f: &PhotoFingerprint, d: f32, index: usize) -> AiProgram {
        let mut program = AiProgram::default();
        // 同一场景反复选中合适的原型时，用小幅色温变化实现多样性，避免改派不相干的题材。
        let variation = (index as f32 * 2.399_963_1).sin() * 0.012 * d * d;
        let temp =
            0.019 * (((look.field_temp + 0.01 * self.taste.warmth) * d + variation) / 0.019).tanh();
        let sat = (look.field_sat + 0.04 * self.taste.atmosphere) * d;
        // 只有轻微的整体色温 / 饱和度点缀，外加一点按画面位置的柔和变化（不压暗边角）
        let phase = (f.dominant_hue + f.quantiles[1] * 3.).sin();
        program.field = Some(SpatialColorField {
            stops: vec![
                FieldStop {
                    shape: FieldShape::Linear([0., 0., 1.]),
                    temperature: temp,
                    hue: 0.,
                    saturation: sat,
                    contrast: 0.,
                },
                FieldStop {
                    shape: FieldShape::Linear([0., -1., 1.]),
                    temperature: 0.003 * phase * d,
                    hue: 0.,
                    saturation: 0.02 * d,
                    contrast: 0.,
                },
            ],
        });
        if look.bloom > 0. && d > 0. {
            program.optics = Some(AtmosphereAndOptics {
                bloom: Some(ProMistBloom {
                    threshold: 0.7,
                    sigma_px: 4.,
                    amount: look.bloom * d,
                }),
                ..Default::default()
            });
        }
        if look.sculpt > 0. && d > 0. {
            let g = look.sculpt * d;
            program.sculpt = Some(WaveletSculpt {
                gains: [1. + 0.3 * g, 1. + g, 1. + 0.8 * g, 1. + 0.3 * g, 1.],
                ..Default::default()
            });
        }
        program
    }
}

/// 成片两两 OkLab 均值距离及三分位影调距离的联合均方根。
pub fn style_spread(photos: &[PhotoFingerprint]) -> f32 {
    let mut sum = 0.;
    let mut n = 0;
    for (j, a) in photos.iter().enumerate() {
        for b in &photos[..j] {
            sum += Vec3::from(a.mean_lab).distance_squared(b.mean_lab.into())
                + Vec3::from(a.quantiles).distance_squared(b.quantiles.into()) / 3.;
            n += 1;
        }
    }
    (sum / n.max(1) as f32).sqrt()
}

/// 全局滑块向量之间的均方根距离（滑块 /100、曝光按 EV），衡量一批配方本身有多不同。
pub fn slider_spread(plans: &[StylePlan]) -> f32 {
    let vec = |g: &GlobalWhiteboxParams| {
        let mut v = vec![
            g.exposure_ev,
            g.contrast / 100.,
            g.highlights / 100.,
            g.shadows / 100.,
            g.whites / 100.,
            g.blacks / 100.,
            g.texture / 100.,
            g.clarity / 100.,
            g.dehaze / 100.,
            g.vibrance / 100.,
            g.saturation / 100.,
        ];
        for b in &g.hsl {
            v.extend([b.hue_shift_deg / 100., b.chroma / 100., b.lightness / 100.]);
        }
        let cg = &g.color_grading;
        for w in [&cg.shadows, &cg.midtones, &cg.highlights, &cg.global] {
            let (s, c) = w.hue_deg.to_radians().sin_cos();
            v.extend([w.chroma / 100. * c, w.chroma / 100. * s]);
        }
        v
    };
    let vs: Vec<Vec<f32>> = plans.iter().map(|p| vec(&p.global)).collect();
    let mut sum = 0.;
    let mut n = 0;
    for (j, a) in vs.iter().enumerate() {
        for b in &vs[..j] {
            sum += a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f32>();
            n += 1;
        }
    }
    (sum / n.max(1) as f32).sqrt()
}

/// 单图报告的时间含成片指纹，失败保留原因和原始顺序。
#[derive(Debug, Clone, Serialize)]
pub struct ItemReport {
    pub index: usize,
    pub elapsed_ms: f64,
    pub error: Option<String>,
    pub fingerprint: Option<PhotoFingerprint>,
}
/// 整批报告，失败项不参与多样性统计。
#[derive(Debug, Serialize)]
pub struct BatchReport {
    pub items: Vec<ItemReport>,
    pub total_ms: f64,
    pub mean_ms: f64,
    pub spread: f32,
    pub workers: usize,
}
/// 输出与输入逐项对齐。
pub struct BatchOutput {
    pub images: Vec<Option<ImageF32>>,
    pub report: BatchReport,
}

/// 执行一张：套用 AiProgram 并测成片指纹；panic 与错误都只影响这一张。
pub fn execute_single_job(
    index: usize,
    img: ImageF32,
    program: &AiProgram,
) -> (Option<ImageF32>, ItemReport) {
    let at = Instant::now();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let out = apply_ai_program(img, program)?;
        let fp = PhotoFingerprint::extract(&out)?;
        Ok::<_, AlbaError>((out, fp))
    }))
    .unwrap_or_else(|_| Err(err("单图处理发生 panic")));
    let (image, fingerprint, error) = match result {
        Ok((i, f)) => (Some(i), Some(f), None),
        Err(e) => (None, None, Some(e.to_string())),
    };
    (
        image,
        ItemReport {
            index,
            elapsed_ms: at.elapsed().as_secs_f64() * 1000.,
            error,
            fingerprint,
        },
    )
}

/// 流式批修：`inputs` 惰性提供原料，`load` 在线程池里把一项原料变成（底图, AiProgram）（例如解码 RAW），
/// 每张做完立即按输入顺序交给 `sink`（例如编码落盘）后释放，内存里同时只有 `workers` 张大图。
pub fn run_heterogeneous_stream<T, L, S>(
    inputs: impl IntoIterator<Item = T>,
    workers: usize,
    load: L,
    mut sink: S,
) -> Result<BatchReport>
where
    T: Send,
    L: Fn(usize, T) -> Result<(ImageF32, AiProgram)> + Sync,
    S: FnMut(usize, Option<ImageF32>, &ItemReport),
{
    let start = Instant::now();
    let workers = workers
        .max(1)
        .min(std::thread::available_parallelism().map_or(1, usize::from));
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .map_err(|e| err(&e.to_string()))?;
    let mut items = Vec::new();
    let mut inputs = inputs.into_iter().enumerate().peekable();
    while inputs.peek().is_some() {
        let chunk: Vec<(usize, T)> = inputs.by_ref().take(workers).collect();
        let results: Vec<(Option<ImageF32>, ItemReport)> = pool.install(|| {
            chunk
                .into_par_iter()
                .map(|(index, raw)| {
                    let at = Instant::now();
                    match load(index, raw) {
                        Ok((img, program)) => {
                            let (out, mut rep) = execute_single_job(index, img, &program);
                            rep.elapsed_ms = at.elapsed().as_secs_f64() * 1000.;
                            (out, rep)
                        }
                        Err(e) => (
                            None,
                            ItemReport {
                                index,
                                elapsed_ms: at.elapsed().as_secs_f64() * 1000.,
                                error: Some(e.to_string()),
                                fingerprint: None,
                            },
                        ),
                    }
                })
                .collect()
        });
        for (img, rep) in results {
            sink(rep.index, img, &rep);
            items.push(rep);
        }
    }
    let spread = style_spread(
        &items
            .iter()
            .filter_map(|i| i.fingerprint.clone())
            .collect::<Vec<_>>(),
    );
    let total_ms = start.elapsed().as_secs_f64() * 1000.;
    let mean_ms = total_ms / items.len().max(1) as f64;
    Ok(BatchReport {
        items,
        total_ms,
        mean_ms,
        spread,
        workers,
    })
}

/// 一个有界 Rayon 池同时供照片和行级任务使用。分窗限制在途大图数量。
pub fn run_heterogeneous_batch(
    jobs: Vec<(ImageF32, AiProgram)>,
    workers: usize,
) -> Result<BatchOutput> {
    let mut images = Vec::with_capacity(jobs.len());
    let report = run_heterogeneous_stream(
        jobs,
        workers,
        |_, job| Ok(job),
        |_, img, _| images.push(img),
    )?;
    Ok(BatchOutput { images, report })
}
