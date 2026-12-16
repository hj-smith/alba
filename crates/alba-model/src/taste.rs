use std::fmt::Write as _;

use serde::{Deserialize, Deserializer, Serialize, Serializer, de};

open_enum! {
    /// 场景桶：品味模型按桶各学一份偏好；用户可以随时加自己的桶。
    pub enum SceneBucket(Custom) {
        Landscape = "landscape",
        ForestWater = "forest_water",
        Night = "night",
        Portrait = "portrait",
        Architecture = "architecture",
        Aerial = "aerial",
    }
}

/// PrefLUT 偏好画像的隐向量维数。
pub const PREF_LUT_LATENT_DIM: usize = 64;
/// PrefLUT 偏好画像的字节数：64 维隐向量 + 1 个强度，均为 f32 小端。
pub const PREF_LUT_PROFILE_BYTES: usize = 260;

/// PrefLUT 紧凑偏好画像：由成对偏好编码而成，不重训即可刷新残差 LUT。
///
/// 二进制形式恰好 260 字节（`latent` 64×f32 + `strength` f32，小端）；
/// JSON 里写成 520 个字符的十六进制串。
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct PrefLutCompactProfile {
    pub latent: [f32; PREF_LUT_LATENT_DIM],
    /// 画像施加强度，0 = 不起作用，1 = 完整
    pub strength: f32,
}

const _: () = assert!(std::mem::size_of::<PrefLutCompactProfile>() == PREF_LUT_PROFILE_BYTES);

impl Default for PrefLutCompactProfile {
    fn default() -> Self {
        Self {
            latent: [0.0; PREF_LUT_LATENT_DIM],
            strength: 1.0,
        }
    }
}

impl PrefLutCompactProfile {
    pub fn to_bytes(&self) -> [u8; PREF_LUT_PROFILE_BYTES] {
        let mut out = [0u8; PREF_LUT_PROFILE_BYTES];
        let values = self.latent.iter().chain(std::iter::once(&self.strength));
        for (chunk, value) in out.as_chunks_mut::<4>().0.iter_mut().zip(values) {
            *chunk = value.to_le_bytes();
        }
        out
    }

    pub fn from_bytes(bytes: &[u8; PREF_LUT_PROFILE_BYTES]) -> Self {
        let mut values = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c));
        let mut latent = [0.0; PREF_LUT_LATENT_DIM];
        for slot in &mut latent {
            *slot = values.next().unwrap_or_default();
        }
        Self {
            latent,
            strength: values.next().unwrap_or_default(),
        }
    }
}

impl Serialize for PrefLutCompactProfile {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut hex = String::with_capacity(PREF_LUT_PROFILE_BYTES * 2);
        for byte in self.to_bytes() {
            let _ = write!(hex, "{byte:02x}");
        }
        serializer.serialize_str(&hex)
    }
}

impl<'de> Deserialize<'de> for PrefLutCompactProfile {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let hex = <std::borrow::Cow<'de, str>>::deserialize(deserializer)?;
        if hex.len() != PREF_LUT_PROFILE_BYTES * 2 {
            return Err(de::Error::invalid_length(hex.len(), &"520 个十六进制字符"));
        }
        let mut bytes = [0u8; PREF_LUT_PROFILE_BYTES];
        for (byte, pair) in bytes.iter_mut().zip(hex.as_bytes().as_chunks::<2>().0) {
            let text = std::str::from_utf8(pair.as_slice()).map_err(de::Error::custom)?;
            *byte = u8::from_str_radix(text, 16).map_err(de::Error::custom)?;
        }
        Ok(Self::from_bytes(&bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_profile() -> PrefLutCompactProfile {
        let mut latent = [0.0; PREF_LUT_LATENT_DIM];
        for (i, v) in latent.iter_mut().enumerate() {
            *v = (i as f32 - 31.5) / 17.0;
        }
        PrefLutCompactProfile {
            latent,
            strength: 0.75,
        }
    }

    #[test]
    fn profile_is_exactly_260_bytes_and_roundtrips() {
        let profile = sample_profile();
        let bytes = profile.to_bytes();
        assert_eq!(bytes.len(), 260);
        assert_eq!(&bytes[256..], &0.75f32.to_le_bytes());
        assert_eq!(PrefLutCompactProfile::from_bytes(&bytes), profile);
    }

    #[test]
    fn profile_json_is_hex_and_roundtrips() {
        let profile = sample_profile();
        let json = serde_json::to_string(&profile).unwrap();
        assert_eq!(json.len(), 520 + 2);
        assert_eq!(
            serde_json::from_str::<PrefLutCompactProfile>(&json).unwrap(),
            profile
        );
    }

    #[test]
    fn custom_scene_bucket_keeps_its_name() {
        let bucket: SceneBucket = serde_json::from_str("\"雪山日出\"").unwrap();
        assert_eq!(bucket, SceneBucket::Custom("雪山日出".into()));
        assert_eq!(serde_json::to_string(&bucket).unwrap(), "\"雪山日出\"");
        assert_eq!(
            serde_json::from_str::<SceneBucket>("\"night\"").unwrap(),
            SceneBucket::Night
        );
    }
}
