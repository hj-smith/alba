//! 以 moxcms 的批量浮点转换保留源精度，仅在导出时量化为 u16。
use crate::lut::Cube;
use alba_model::{AlbaError, ColorDomain, Result};
use moxcms::{ColorProfile, Layout, curve_from_gamma};
fn err(e: moxcms::CmsError) -> AlbaError {
    AlbaError::Render(e.to_string())
}
/// 获取目标编码对应的完整 ICC。
pub fn profile(domain: ColorDomain) -> Result<ColorProfile> {
    Ok(match domain {
        ColorDomain::Srgb => ColorProfile::new_srgb(),
        ColorDomain::AdobeRgb => ColorProfile::new_adobe_rgb(),
        ColorDomain::DisplayP3 => ColorProfile::new_display_p3(),
        ColorDomain::ProPhotoRgb => ColorProfile::new_pro_photo_rgb(),
        ColorDomain::LinearRec2020 => {
            let mut p = ColorProfile::new_bt2020();
            p.red_trc = Some(curve_from_gamma(1.));
            p.green_trc = p.red_trc.clone();
            p.blue_trc = p.red_trc.clone();
            p
        }
        _ => return Err(AlbaError::Unsupported(format!("ICC {domain:?}"))),
    })
}
fn convert(rgb: &[f32], src: ColorProfile, dst: &ColorProfile) -> Result<Vec<f32>> {
    let tx = src
        .create_transform_f32(Layout::Rgb, dst, Layout::Rgb, Default::default())
        .map_err(err)?;
    let mut out = vec![0.; rgb.len()];
    tx.transform(rgb, &mut out).map_err(err)?;
    Ok(out)
}
pub fn decode_rgb(rgb: &[f32], icc: &[u8]) -> Result<Vec<f32>> {
    convert(
        rgb,
        ColorProfile::new_from_slice(icc).map_err(err)?,
        &profile(ColorDomain::LinearRec2020)?,
    )
}
/// 线性 Rec.2020 交错 RGB → 目标 16 位 RGB 与可嵌入的 ICC 字节。
pub fn encode16(rgb: &[f32], domain: ColorDomain) -> Result<(Vec<u16>, Vec<u8>)> {
    let dst = profile(domain)?;
    let encoded = convert(rgb, profile(ColorDomain::WORKING)?, &dst)?;
    Ok((
        encoded
            .iter()
            .map(|v| (v.clamp(0., 1.) * 65535.).round() as u16)
            .collect(),
        dst.encode().map_err(err)?,
    ))
}
/// 用带 sRGB 传递函数的 Rec.2020 网格分配更多暗部节点，覆盖整个工作色域。
pub fn display_lut(icc: &[u8]) -> Result<Cube> {
    let dst = ColorProfile::new_from_slice(icc).map_err(err)?;
    let mut cube = Cube::identity(33);
    let samples: Vec<_> = cube
        .values
        .iter()
        .flat_map(|v| v.to_array().map(crate::lut::decode_srgb))
        .collect();
    let encoded = convert(&samples, profile(ColorDomain::WORKING)?, &dst)?;
    for (p, c) in cube.values.iter_mut().zip(encoded.as_chunks::<3>().0) {
        *p = glam::Vec3::from_slice(c)
    }
    Ok(cube)
}
