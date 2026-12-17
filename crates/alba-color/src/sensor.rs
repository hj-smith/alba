//! 原码值域标定。掩码先于白平衡产生，超白和读出噪声均保留。
use alba_model::{AlbaError, Result, SensorFrame, SensorLayout};
use rayon::prelude::*;

/// 2×2 CFA 从左上开始，行优先。
#[derive(Debug, Clone, Copy)]
pub struct Bayer(pub [usize; 4]);
impl Bayer {
    pub const RGGB: Self = Self([0, 1, 1, 2]);
    pub const BGGR: Self = Self([2, 1, 1, 0]);
    pub const GBRG: Self = Self([1, 2, 0, 1]);
    pub const GRBG: Self = Self([1, 0, 2, 1]);
    pub fn at(self, x: usize, y: usize) -> usize {
        self.0[(y % 2) * 2 + x % 2]
    }
}
/// 重复图案按行、列、通道排列，单通道时直接按位置取值。
pub struct BlackPattern<'a> {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub levels: &'a [f32],
}
impl BlackPattern<'_> {
    pub fn at(&self, x: usize, y: usize, c: usize) -> f32 {
        self.levels
            [((y % self.height) * self.width + x % self.width) * self.channels + c % self.channels]
    }
}
/// 只搜索标称满井顶部四分之一，要求局部异常且峰上方样本稀少。
pub fn detect_white(raw: &[u16], bits: u8, declared: Option<f32>) -> f32 {
    let max = if (1..=16).contains(&bits) {
        (1usize << bits) - 1
    } else {
        65535
    };
    let ceiling = declared.filter(|&v| v > 0.).unwrap_or(max as f32);
    let mut hist = vec![0usize; 65536];
    for &x in raw {
        hist[x as usize] += 1
    }
    let mut above = 0;
    for p in (max * 3 / 4..=max).rev() {
        let n = hist[p];
        if above > raw.len() / 500 {
            break;
        }
        if n >= 8.max(raw.len() / 10000)
            && n * 4 > hist[p.saturating_sub(32)..p].iter().sum::<usize>()
            && (p as f32) <= ceiling
            && declared != Some(p as f32)
        {
            return ceiling.min(p as f32 * 0.995);
        }
        above += n;
    }
    ceiling
}
/// 每个 2×2 单元的四个饱和位，位序与 Bayer 一致。
#[derive(Clone, Copy, Debug)]
pub struct Mask(pub u8);
impl Mask {
    pub fn partial(self) -> bool {
        self.0 != 0 && self.0 != 15
    }
    pub fn full(self) -> bool {
        self.0 == 15
    }
}
/// 归一化马赛克，边缘不完整单元的掩码复制同相位像素。
pub struct Mosaic {
    pub width: usize,
    pub height: usize,
    pub phase: Bayer,
    pub samples: Vec<f32>,
    pub masks: Vec<Mask>,
    pub white: [f32; 4],
}
impl Mosaic {
    pub fn clipped(&self, x: usize, y: usize) -> bool {
        self.masks[y / 2 * self.width.div_ceil(2) + x / 2].0 & (1 << ((y % 2) * 2 + x % 2)) != 0
    }
}
/// 校验相位并解析有效白电平，CPU 和 GPU 共用。
pub fn calibration(frame: &SensorFrame) -> Result<(Bayer, [f32; 4])> {
    let f = &frame.info;
    let (w, h) = (f.width as usize, f.height as usize);
    let phase = match &f.layout {
        SensorLayout::Cfa {
            width: 2,
            height: 2,
            colors,
        } => match colors.as_slice() {
            [0, 1, 1, 2] => Bayer::RGGB,
            [1, 0, 2, 1] => Bayer::GRBG,
            [2, 1, 1, 0] => Bayer::BGGR,
            [1, 2, 0, 1] => Bayer::GBRG,
            _ => return Err(AlbaError::Unsupported("未知 Bayer 相位".into())),
        },
        _ => return Err(AlbaError::Unsupported("需要 Bayer CFA".into())),
    };
    if w < 2 || h < 2 || frame.data.len() != w * h {
        return Err(AlbaError::Decode("CFA 尺寸与码值不符".into()));
    }
    let mut white = f.white_level;
    if white.iter().any(|&v| v <= 0.) {
        let auto = detect_white(&frame.data, f.bits_per_sample, None);
        white = white.map(|v| if v > 0. { v } else { auto });
    }
    Ok((phase, white))
}

/// 高光剪切掩码阈值在归一化域的比值（默认 1.0；若解码器记录了低于白电平的堆积峰阈值，
/// 仅影响高光掩码判定，绝不改变全图白电平归一化分母与曝光）。
pub fn clip_ratio(frame: &SensorFrame, white: [f32; 4]) -> f32 {
    let f = &frame.info;
    let Some(thresh) = f
        .extra
        .get("highlight_mask_threshold")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .filter(|&v| v.is_finite() && v > 0.)
    else {
        return 1.0;
    };
    let mut ratio = 1.0_f32;
    for (&w, &b) in white.iter().zip(&f.black_level) {
        let span = w - b;
        if span > 1.0 && thresh > b && thresh < w {
            ratio = ratio.min(((thresh - b) / span).clamp(0.5, 1.0));
        }
    }
    ratio
}
/// 显式 WhiteLevel 优先。白电平缺失时，从码值直方图推断。
pub fn normalize(frame: &SensorFrame, pattern: Option<&BlackPattern<'_>>) -> Result<Mosaic> {
    let (phase, white) = calibration(frame)?;
    let clip = clip_ratio(frame, white);
    let f = &frame.info;
    let (w, h) = (f.width as usize, f.height as usize);
    let default_black = BlackPattern {
        width: 2,
        height: 2,
        channels: 1,
        levels: &f.black_level,
    };
    let black = pattern.unwrap_or(&default_black);
    let samples: Vec<_> = frame
        .data
        .par_iter()
        .enumerate()
        .map(|(i, &s)| {
            let (x, y) = (i % w, i / w);
            let b = black.at(x, y, phase.at(x, y));
            let a = white[(y % 2) * 2 + x % 2];
            (s as f32 - b) / (a - b).max(1.0)
        })
        .collect();
    let stride = w.div_ceil(2);
    let masks = (0..stride * h.div_ceil(2))
        .into_par_iter()
        .map(|i| {
            let mut m = 0;
            for k in 0..4 {
                let x = i % stride * 2 + k % 2;
                let y = i / stride * 2 + k / 2;
                let p = if y >= h { y - 2 } else { y };
                let q = if x >= w { x - 2 } else { x };
                m |= ((samples[p * w + q] >= clip) as u8) << k;
            }
            Mask(m)
        })
        .collect();
    Ok(Mosaic {
        width: w,
        height: h,
        phase,
        samples,
        masks,
        white,
    })
}
