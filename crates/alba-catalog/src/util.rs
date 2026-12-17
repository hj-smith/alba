use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use alba_model::{AlbaError, Extra};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

pub(crate) fn store_err(e: rusqlite::Error) -> AlbaError {
    AlbaError::Store(e.to_string())
}

/// 现在的 Unix 毫秒（UTC）。
pub fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or_default()
}

static SEQ: AtomicU64 = AtomicU64::new(0);

/// 时间序标识：`<前缀>_<毫秒 12 位十六进制><进程 4 位><序号 6 位>`，按文本排序即按创建先后。
pub fn new_id(prefix: &str) -> String {
    let seq = SEQ.fetch_add(1, Ordering::Relaxed) & 0xff_ffff;
    let pid = std::process::id() & 0xffff;
    format!("{prefix}_{:012x}{pid:04x}{seq:06x}", now_ms())
}

/// 字节的 SHA-256（小写十六进制）。
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// RFC 7386 JSON Merge Patch：对象逐键合并，`null` 删除该键，其余类型整体替换。
pub fn json_merge_patch(target: &mut Value, patch: &Value) {
    let Value::Object(patch_map) = patch else {
        *target = patch.clone();
        return;
    };
    if !target.is_object() {
        *target = Value::Object(Map::new());
    }
    let target_map = target.as_object_mut().expect("上面刚保证是对象");
    for (key, value) in patch_map {
        if value.is_null() {
            target_map.remove(key);
        } else {
            json_merge_patch(target_map.entry(key.clone()).or_insert(Value::Null), value);
        }
    }
}

pub(crate) fn extra_to_json(extra: &Extra) -> String {
    serde_json::to_string(extra).unwrap_or_else(|_| "{}".to_owned())
}

pub(crate) fn extra_from_json(text: &str) -> Extra {
    serde_json::from_str(text).unwrap_or_default()
}

pub(crate) fn strings_from_json(text: &str) -> Vec<String> {
    serde_json::from_str(text).unwrap_or_default()
}

/// 把用户输入的查询拆成词，每个词都要命中（`LIKE %词%`）。
pub(crate) fn like_terms(query: &str) -> Vec<String> {
    query
        .split_whitespace()
        .map(|w| format!("%{}%", w.replace('%', "\\%").replace('_', "\\_")))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn merge_patch_follows_rfc7386() {
        let mut doc = json!({"a": "b", "c": {"d": "e", "f": "g"}});
        json_merge_patch(&mut doc, &json!({"a": "z", "c": {"f": null}}));
        assert_eq!(doc, json!({"a": "z", "c": {"d": "e"}}));
    }

    #[test]
    fn ids_are_unique_and_ordered() {
        let a = new_id("r");
        let b = new_id("r");
        assert_ne!(a, b);
        assert!(a < b);
    }

    #[test]
    fn sha256_known_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
