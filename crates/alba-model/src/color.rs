open_enum! {
    /// 色彩域。主工作域是场景线性 Rec.2020（D65）；其余用于 LUT 输入域识别和导出。
    #[derive(Default)]
    pub enum ColorDomain(Other) {
        /// 相机原生 RGB（去马赛克后、相机矩阵之前）
        CameraNative = "camera_native",
        /// 场景线性 Rec.2020，D65 白点——显影管线唯一工作域
        #[default]
        LinearRec2020 = "linear_rec2020",
        Srgb = "srgb",
        Rec709 = "rec709",
        DisplayP3 = "display_p3",
        AdobeRgb = "adobe_rgb",
        /// ProPhoto RGB（ROMM，D50）
        ProPhotoRgb = "prophoto_rgb",
    }
}

impl ColorDomain {
    /// 显影管线工作域。
    pub const WORKING: Self = Self::LinearRec2020;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_and_unknown_domains_roundtrip() {
        for text in ["srgb", "linear_rec2020", "aces_ap1"] {
            let json = format!("\"{text}\"");
            let domain: ColorDomain = serde_json::from_str(&json).unwrap();
            assert_eq!(serde_json::to_string(&domain).unwrap(), json);
        }
        assert_eq!(
            serde_json::from_str::<ColorDomain>("\"aces_ap1\"").unwrap(),
            ColorDomain::Other("aces_ap1".into())
        );
    }
}
