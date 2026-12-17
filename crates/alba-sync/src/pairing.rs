//! Praxis Open Protocol 0.1。一个数据目录由一个服务实例负责。
use crate::{now, read_json, timestamp, write_json};
use alba_model::{AlbaError, Extra, Result};
use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
use rand::{Rng, RngCore, rngs::OsRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::VecDeque,
    path::{Path, PathBuf},
    time::{Duration, Instant, SystemTime},
};
use subtle::ConstantTimeEq;

const TTL: Duration = Duration::from_secs(300);

/// 配对失败类别对应协议状态码。
#[derive(Debug, thiserror::Error)]
pub enum PairError {
    #[error("配对已关闭")]
    Disabled,
    #[error("配对码无效或已过期")]
    Invalid,
    #[error("尝试过多，请稍后再试")]
    Limited,
    #[error(transparent)]
    Storage(#[from] AlbaError),
}

/// 对外设备资料，不包含任何密钥材料。
#[derive(Default, Clone, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Device {
    pub id: String,
    pub name: String,
    pub platform: String,
    pub created_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_used_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revoked_at: Option<String>,
    pub admin: bool,
    pub scopes: Vec<String>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct StoredDevice {
    token_hash: String,
    #[serde(flatten)]
    public: Device,
    #[serde(flatten)]
    extra: Extra,
}
#[derive(Default, Clone, Serialize, Deserialize)]
#[serde(default)]
struct Disk {
    enabled: bool,
    devices: Vec<StoredDevice>,
    #[serde(flatten)]
    extra: Extra,
}

/// 配对开关、公开设备清单与未过期码数。
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PairingState {
    pub enabled: bool,
    pub devices: Vec<Device>,
    pub active_code_count: usize,
}
/// 过期时间为 UTC ISO 8601。
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PairingCode {
    pub code: String,
    pub expires_at: String,
}
/// 仅在成功兑换时返回一次。
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Grant {
    pub device_id: String,
    pub token: String,
    pub device: Device,
}

/// 配对码和失败窗口只留内存。写盘成功后再切换设备表。
pub struct PairingStore {
    path: PathBuf,
    disk: Disk,
    codes: VecDeque<(String, Instant, Vec<String>)>,
    failures: VecDeque<Instant>,
}
impl PairingStore {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let path = dir.as_ref().join("device-tokens.json");
        Ok(Self {
            disk: read_json(&path)?,
            path,
            codes: VecDeque::new(),
            failures: VecDeque::new(),
        })
    }
    fn commit(&mut self, next: Disk) -> Result<()> {
        write_json(&self.path, &next)?;
        self.disk = next;
        Ok(())
    }
    pub fn enabled(&self) -> bool {
        self.disk.enabled
    }
    pub fn set_enabled(&mut self, enabled: bool) -> Result<()> {
        if enabled != self.enabled() {
            self.commit(Disk {
                enabled,
                ..self.disk.clone()
            })?;
        }
        if !enabled {
            self.codes.clear();
            self.failures.clear();
        }
        Ok(())
    }
    fn prune(&mut self) {
        let now = Instant::now();
        self.codes.retain(|(_, expiry, _)| *expiry > now);
        self.failures
            .retain(|t| now.duration_since(*t) < Duration::from_secs(60));
    }
    pub fn state(&mut self) -> PairingState {
        self.prune();
        PairingState {
            enabled: self.enabled(),
            devices: self.disk.devices.iter().map(|d| d.public.clone()).collect(),
            active_code_count: self.codes.len(),
        }
    }
    /// 返回最近签发且仍未过期、未被消费的 6 位一次性配对码（无则 `None`）。
    pub fn latest_active_code(&mut self) -> Option<String> {
        self.prune();
        self.codes.back().map(|(c, _, _)| c.clone())
    }
    pub fn create_code(&mut self) -> Result<PairingCode, PairError> {
        self.create_code_with_scopes(TTL, Vec::new())
    }
    pub fn create_code_with_scopes(
        &mut self,
        ttl: Duration,
        scopes: Vec<String>,
    ) -> Result<PairingCode, PairError> {
        if !self.enabled() {
            return Err(PairError::Disabled);
        }
        self.prune();
        let code = loop {
            let candidate = format!("{:06}", OsRng.gen_range(0..1_000_000));
            if !self.codes.iter().any(|(c, _, _)| c == &candidate) {
                break candidate;
            }
        };
        if self.codes.len() == 5 {
            self.codes.pop_front();
        }
        self.codes
            .push_back((code.clone(), Instant::now() + ttl, scopes));
        Ok(PairingCode {
            code,
            expires_at: timestamp(SystemTime::now() + ttl),
        })
    }
    pub fn exchange(
        &mut self,
        code: &str,
        device_name: &str,
        platform: &str,
    ) -> Result<Grant, PairError> {
        if !self.enabled() {
            return Err(PairError::Disabled);
        }
        self.prune();
        if self.failures.len() >= 10 {
            return Err(PairError::Limited);
        }
        let Some(pos) = self.codes.iter().position(|(c, _, _)| c == code) else {
            if !self.codes.is_empty() {
                self.failures.push_back(Instant::now());
            }
            return Err(PairError::Invalid);
        };
        let mut secret = [0; 32];
        OsRng.fill_bytes(&mut secret);
        let token = URL_SAFE_NO_PAD.encode(secret);
        let device_id = uuid::Uuid::new_v4().to_string();
        let mut next = self.disk.clone();
        next.devices.push(StoredDevice {
            token_hash: format!("{:x}", Sha256::digest(&token)),
            public: Device {
                id: device_id.clone(),
                name: device_name.into(),
                platform: platform.into(),
                created_at: now(),
                scopes: self.codes[pos].2.clone(),
                ..Device::default()
            },
            extra: Extra::new(),
        });
        let device = next.devices.last().unwrap().public.clone();
        self.commit(next)?;
        self.codes.remove(pos);
        Ok(Grant {
            device_id,
            token,
            device,
        })
    }
    /// 与 Praxis 一样，使用时间内存实时更新，随下次设备写入一起持久化。
    pub fn verify(&mut self, token: &str) -> Option<Device> {
        if !self.enabled() {
            return None;
        }
        let hash = format!("{:x}", Sha256::digest(token));
        let d = self.disk.devices.iter_mut().find(|d| {
            d.public.revoked_at.is_none()
                && bool::from(d.token_hash.as_bytes().ct_eq(hash.as_bytes()))
        })?;
        d.public.last_used_at = Some(now());
        Some(d.public.clone())
    }
    fn edit(&mut self, id: &str, f: impl FnOnce(&mut Device)) -> Result<Device> {
        let mut next = self.disk.clone();
        let d = next
            .devices
            .iter_mut()
            .find(|d| d.public.id == id)
            .ok_or_else(|| AlbaError::NotFound(id.into()))?;
        f(&mut d.public);
        let result = d.public.clone();
        self.commit(next)?;
        Ok(result)
    }
    pub fn revoke(&mut self, id: &str) -> Result<Device> {
        self.edit(id, |d| {
            d.revoked_at.get_or_insert_with(now);
        })
    }
    /// 只由桌面宿主显式授权，手机不能自行声明管理员。
    pub fn update_device_scopes(&mut self, device_id: &str, scopes: Vec<String>) -> Result<Device> {
        self.set_scopes(device_id, scopes)
    }
    pub fn set_scopes(&mut self, id: &str, scopes: Vec<String>) -> Result<Device> {
        self.edit(id, |d| d.scopes = scopes)
    }
    pub fn set_admin(&mut self, id: &str, admin: bool) -> Result<Device> {
        self.edit(id, |d| d.admin = admin)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn failed_persist_does_not_consume_code() {
        let dir = tempfile::tempdir().unwrap();
        let mut s = PairingStore::open(dir.path()).unwrap();
        s.set_enabled(true).unwrap();
        let code = s.create_code().unwrap().code;
        let path = s.path.clone();
        s.path = dir.path().to_owned();
        assert!(matches!(
            s.exchange(&code, "A", "ios"),
            Err(PairError::Storage(_))
        ));
        assert_eq!(s.state().active_code_count, 1);
        assert!(s.state().devices.is_empty());
        s.path = path;
        s.exchange(&code, "B", "ios").unwrap();
        assert_eq!(s.state().devices[0].name, "B");
    }
    #[test]
    fn code_lifetime_eviction_and_window() {
        let dir = tempfile::tempdir().unwrap();
        let mut s = PairingStore::open(dir.path()).unwrap();
        assert!(matches!(s.create_code(), Err(PairError::Disabled)));
        s.set_enabled(true).unwrap();
        let first = s.create_code().unwrap();
        for _ in 0..5 {
            s.create_code().unwrap();
        }
        assert_eq!(s.state().active_code_count, 5);
        assert!(matches!(
            s.exchange(&first.code, "", ""),
            Err(PairError::Invalid)
        ));
        s.codes[0].1 = Instant::now();
        assert_eq!(s.state().active_code_count, 4);
        s.failures = VecDeque::from([Instant::now() - Duration::from_secs(60); 10]);
        let code = s.codes[0].0.clone();
        let g = s.exchange(&code, "", "").unwrap();
        s.set_admin(&g.device_id, true).unwrap();
        s.set_enabled(false).unwrap();
        assert!(s.verify(&g.token).is_none());
        s.set_enabled(true).unwrap();
        assert_eq!(s.state().active_code_count, 0);
        assert!(
            PairingStore::open(dir.path())
                .unwrap()
                .verify(&g.token)
                .unwrap()
                .admin
        );
    }
}
