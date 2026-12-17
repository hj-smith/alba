//! 外部生成器只提供图像，网络调用与凭据归应用层。
use super::*;
/// 已渲染图像的来源标识，不保存密钥。
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub enum GenerationSource {
    #[default]
    External,
    ComfyUi {
        workflow: String,
        model: String,
    },
    Cloud {
        provider: String,
        model: String,
    },
}
/// JPEG/PNG 字节按 sRGB 解码，也可用 compose_generative_layer 直接传递浮点工作图。
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct GenerativeLayerSpec {
    pub source: GenerationSource,
    pub bytes: Vec<u8>,
    pub mask: Mask,
    pub feather_px: f32,
    pub preserve_high_freq_detail: f32,
    pub detail_sigma_px: f32,
    pub harmonize: f32,
    pub opacity: f32,
    #[serde(flatten)]
    pub extra: Extra,
}
impl Default for GenerativeLayerSpec {
    fn default() -> Self {
        Self {
            source: GenerationSource::External,
            bytes: vec![],
            mask: Mask::Full,
            feather_px: 3.,
            preserve_high_freq_detail: 0.7,
            detail_sigma_px: 1.6,
            harmonize: 1.,
            opacity: 1.,
            extra: Extra::new(),
        }
    }
}
/// 将 sRGB 返回图转换为线性工作域。
pub fn decode_srgb(bytes: &[u8]) -> Result<ImageF32> {
    let src = image::load_from_memory(bytes)
        .map_err(|e| AlbaError::Decode(e.to_string()))?
        .into_rgb32f();
    let mut i = ImageF32 {
        width: src.width(),
        height: src.height(),
        data: src.into_raw(),
        domain: ColorDomain::WORKING,
    };
    let m = matrix::srgb().inverse();
    edit(&mut i, |_, p| m * p.map(alba_color::lut::decode_srgb));
    Ok(i)
}
impl GenerativeLayerSpec {
    pub(crate) fn apply(&self, i: &mut ImageF32) -> Result<()> {
        compose_generative_layer(i, &decode_srgb(&self.bytes)?, self)
    }
}
fn scaled(src: &ImageF32, w: usize, h: usize, k: usize) -> Vec3 {
    let (sw, sh) = dims(src);
    let pos = |u: usize, n: usize, m: usize| {
        ((u as f32 + 0.5) * m as f32 / n as f32 - 0.5).clamp(0., (m - 1) as f32)
    };
    let x = pos(k % w, w, sw);
    let y = pos(k / w, h, sh);
    let row = |r: usize| {
        px(src, r * sw + x as usize).lerp(px(src, r * sw + (x as usize + 1).min(sw - 1)), x.fract())
    };
    row(y as usize).lerp(row((y as usize + 1).min(sh - 1)), y.fract())
}
/// 以掩码边缘的 OkLab 均差协调颜色，按通道替换高频，线性光下羽化。
pub fn compose_generative_layer(
    i: &mut ImageF32,
    generated: &ImageF32,
    spec: &GenerativeLayerSpec,
) -> Result<()> {
    check(i)?;
    check(generated)?;
    let (w, h) = dims(i);
    let n = w * h;
    let mut alpha = spec.mask.raster(w, h)?;
    if spec.feather_px > 0. && !matches!(spec.mask, Mask::Full) {
        alpha = blur(&alpha, w, h, spec.feather_px)
    }
    let mut layer: Vec<_> = (0..n)
        .into_par_iter()
        .map(|k| scaled(generated, w, h, k))
        .collect();
    if spec.harmonize != 0. && !matches!(spec.mask, Mask::Full) {
        let (delta, sum) = (0..n)
            .into_par_iter()
            .map(|k| {
                let (x, y) = grad(&alpha, k, w, h);
                let weight = x.hypot(y) as f64;
                if weight == 0. {
                    (glam::DVec3::ZERO, 0.)
                } else {
                    (
                        (to_lab(px(i, k)) - to_lab(layer[k])).as_dvec3() * weight,
                        weight,
                    )
                }
            })
            .reduce(|| (glam::DVec3::ZERO, 0.), |(a, b), (c, d)| (a + c, b + d));
        if sum > 0. {
            let correction = (delta / sum).as_vec3() * spec.harmonize.clamp(0., 1.);
            layer
                .par_iter_mut()
                .for_each(|v| *v = from_lab(to_lab(*v) + correction));
        }
    }
    // G + t·high(I-G) 精确保留原片与生成图之间的高频差，避免叠加两份纹理。
    let detail = spec.preserve_high_freq_detail.clamp(0., 1.);
    if detail > 0. {
        for c in 0..3 {
            let residual: Vec<_> = layer
                .par_iter()
                .enumerate()
                .map(|(k, p)| i.data[k * 3 + c] - p[c])
                .collect();
            let low = blur(&residual, w, h, spec.detail_sigma_px);
            layer
                .par_iter_mut()
                .enumerate()
                .for_each(|(k, p)| p[c] += (residual[k] - low[k]) * detail);
        }
    }
    edit(i, |k, p| {
        p.lerp(
            layer[k],
            alpha[k].clamp(0., 1.) * spec.opacity.clamp(0., 1.),
        )
    });
    Ok(())
}
