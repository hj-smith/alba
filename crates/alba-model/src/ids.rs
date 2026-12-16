use std::fmt;

use serde::{Deserialize, Serialize};

/// 一张原片的身份：原片字节的 BLAKE3 哈希（小写十六进制，64 字符）。
///
/// 文件改名、挪盘、上 NAS 后身份不变；配方、缓存、品味记录都挂在它上面。
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct AssetId(String);

impl AssetId {
    /// 由原片全部字节算出身份。
    pub fn from_bytes(bytes: &[u8]) -> Self {
        Self::from_hash(blake3::hash(bytes))
    }

    /// 由流式算好的哈希得到身份（大文件边读边算，见 [`blake3::Hasher`]）。
    pub fn from_hash(hash: blake3::Hash) -> Self {
        Self(hash.to_hex().to_string())
    }

    /// 直接用已知文本（例如从目录库读回）。
    pub fn new(text: impl Into<String>) -> Self {
        Self(text.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for AssetId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// 一版配方的身份。生成规则由存储层定（时间序 ID 即可），这里只约定是一段文本。
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RecipeId(String);

impl RecipeId {
    pub fn new(text: impl Into<String>) -> Self {
        Self(text.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for RecipeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asset_id_is_blake3_hex() {
        // BLAKE3 官方测试向量："abc"
        assert_eq!(
            AssetId::from_bytes(b"abc").as_str(),
            "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
        );
    }

    #[test]
    fn streamed_hash_equals_one_shot() {
        let data = vec![7u8; 1 << 20];
        let mut hasher = blake3::Hasher::new();
        for chunk in data.chunks(64 * 1024) {
            hasher.update(chunk);
        }
        assert_eq!(
            AssetId::from_hash(hasher.finalize()),
            AssetId::from_bytes(&data)
        );
    }
}
