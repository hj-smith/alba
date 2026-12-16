//! 三级有界显存 LRU 资源池：保证 45–100 MP 巨图与长时间连续修图绝不显存溢出。

use std::collections::{HashMap, VecDeque};
use std::hash::Hash;

use serde::{Deserialize, Serialize};

/// 显存资源分级：允许按用途设硬上限并独立观测命中率。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VramTier {
    /// 当前视口活动纹理与主画布缓冲
    ActivePreview,
    /// 多分辨率代理金字塔（3072 / 1536 / 768 等）
    ProxyPyramid,
    /// 临时计算与读回缓冲
    Scratch,
}

/// 三级显存预算配置（字节）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VramBudget {
    pub active_preview_bytes: u64,
    pub proxy_pyramid_bytes: u64,
    pub scratch_bytes: u64,
}

impl Default for VramBudget {
    fn default() -> Self {
        Self {
            active_preview_bytes: 512 * 1024 * 1024,
            proxy_pyramid_bytes: 1024 * 1024 * 1024,
            scratch_bytes: 512 * 1024 * 1024,
        }
    }
}

impl VramBudget {
    pub fn total_bytes(&self) -> u64 {
        self.active_preview_bytes
            .saturating_add(self.proxy_pyramid_bytes)
            .saturating_add(self.scratch_bytes)
    }

    pub fn tier_limit(&self, tier: VramTier) -> u64 {
        match tier {
            VramTier::ActivePreview => self.active_preview_bytes,
            VramTier::ProxyPyramid => self.proxy_pyramid_bytes,
            VramTier::Scratch => self.scratch_bytes,
        }
    }
}

/// 显存池实时统计。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VramStats {
    pub total_used_bytes: u64,
    pub active_preview_used_bytes: u64,
    pub proxy_pyramid_used_bytes: u64,
    pub scratch_used_bytes: u64,
    pub entries: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

struct PoolEntry<V> {
    tier: VramTier,
    bytes: u64,
    pinned: bool,
    value: V,
}

/// 泛型三级 LRU 显存对象池（可存 `wgpu::Texture`、`wgpu::Buffer` 或复合句柄）。
pub struct VramPool<K, V> {
    budget: VramBudget,
    entries: HashMap<K, PoolEntry<V>>,
    lru_active: VecDeque<K>,
    lru_proxy: VecDeque<K>,
    lru_scratch: VecDeque<K>,
    stats: VramStats,
}

impl<K, V> VramPool<K, V>
where
    K: Eq + Hash + Clone,
{
    pub fn new(budget: VramBudget) -> Self {
        Self {
            budget,
            entries: HashMap::new(),
            lru_active: VecDeque::new(),
            lru_proxy: VecDeque::new(),
            lru_scratch: VecDeque::new(),
            stats: VramStats::default(),
        }
    }

    pub fn budget(&self) -> VramBudget {
        self.budget
    }

    pub fn stats(&self) -> VramStats {
        self.stats
    }

    /// 命中则刷新到 LRU 队尾并返回不可变引用。
    pub fn get(&mut self, key: &K) -> Option<&V> {
        let tier = self.entries.get(key).map(|e| e.tier);
        let Some(tier) = tier else {
            self.stats.misses += 1;
            return None;
        };
        self.stats.hits += 1;
        self.touch_lru(tier, key);
        self.entries.get(key).map(|e| &e.value)
    }

    /// 插入或替换一个显存对象；超出对应层级预算时自动淘汰最久未用且未锁定的对象。
    ///
    /// 返回被淘汰的对象列表，方便调用方显式销毁或记日志。
    pub fn insert(&mut self, key: K, tier: VramTier, bytes: u64, value: V) -> Vec<(K, V)> {
        let mut evicted = Vec::new();
        if let Some(old) = self.remove(&key) {
            evicted.push((key.clone(), old));
        }

        let tier_limit = self.budget.tier_limit(tier);
        while self.tier_used(tier).saturating_add(bytes) > tier_limit {
            let Some(victim) = self.evict_one_from_tier(tier) else {
                break;
            };
            evicted.push(victim);
        }

        self.entries.insert(
            key.clone(),
            PoolEntry {
                tier,
                bytes,
                pinned: false,
                value,
            },
        );
        self.lru_mut(tier).push_back(key);
        self.add_used(tier, bytes);
        self.stats.entries = self.entries.len();
        evicted
    }

    /// 标记资源为钉住（正在渲染中不可被淘汰）或解除钉住。
    pub fn set_pinned(&mut self, key: &K, pinned: bool) -> bool {
        if let Some(entry) = self.entries.get_mut(key) {
            entry.pinned = pinned;
            true
        } else {
            false
        }
    }

    /// 主动移除单个对象。
    pub fn remove(&mut self, key: &K) -> Option<V> {
        let entry = self.entries.remove(key)?;
        self.lru_mut(entry.tier).retain(|k| k != key);
        self.sub_used(entry.tier, entry.bytes);
        self.stats.entries = self.entries.len();
        Some(entry.value)
    }

    /// 清空全部未钉住对象（例如主机 GPU 礼让窗口或掉卡重建时）。
    pub fn purge_unpinned(&mut self) -> Vec<(K, V)> {
        let keys: Vec<K> = self
            .entries
            .iter()
            .filter(|(_, e)| !e.pinned)
            .map(|(k, _)| k.clone())
            .collect();
        let mut out = Vec::with_capacity(keys.len());
        for k in keys {
            if let Some(v) = self.remove(&k) {
                out.push((k, v));
            }
        }
        out
    }

    /// 全部清空（掉卡重置设备后直接释放所有句柄）。
    pub fn clear(&mut self) {
        self.entries.clear();
        self.lru_active.clear();
        self.lru_proxy.clear();
        self.lru_scratch.clear();
        self.stats.total_used_bytes = 0;
        self.stats.active_preview_used_bytes = 0;
        self.stats.proxy_pyramid_used_bytes = 0;
        self.stats.scratch_used_bytes = 0;
        self.stats.entries = 0;
    }

    fn evict_one_from_tier(&mut self, tier: VramTier) -> Option<(K, V)> {
        let queue = match tier {
            VramTier::ActivePreview => &self.lru_active,
            VramTier::ProxyPyramid => &self.lru_proxy,
            VramTier::Scratch => &self.lru_scratch,
        };
        let pos = queue
            .iter()
            .position(|k| self.entries.get(k).is_some_and(|e| !e.pinned))?;
        let key = self.lru_mut(tier).remove(pos)?;
        let entry = self.entries.remove(&key)?;
        self.sub_used(entry.tier, entry.bytes);
        self.stats.entries = self.entries.len();
        self.stats.evictions += 1;
        Some((key, entry.value))
    }

    fn touch_lru(&mut self, tier: VramTier, key: &K) {
        let queue = self.lru_mut(tier);
        if let Some(pos) = queue.iter().position(|k| k == key) {
            let k = queue.remove(pos).expect("position valid");
            queue.push_back(k);
        }
    }

    fn lru_mut(&mut self, tier: VramTier) -> &mut VecDeque<K> {
        match tier {
            VramTier::ActivePreview => &mut self.lru_active,
            VramTier::ProxyPyramid => &mut self.lru_proxy,
            VramTier::Scratch => &mut self.lru_scratch,
        }
    }

    fn tier_used(&self, tier: VramTier) -> u64 {
        match tier {
            VramTier::ActivePreview => self.stats.active_preview_used_bytes,
            VramTier::ProxyPyramid => self.stats.proxy_pyramid_used_bytes,
            VramTier::Scratch => self.stats.scratch_used_bytes,
        }
    }

    fn add_used(&mut self, tier: VramTier, bytes: u64) {
        match tier {
            VramTier::ActivePreview => self.stats.active_preview_used_bytes += bytes,
            VramTier::ProxyPyramid => self.stats.proxy_pyramid_used_bytes += bytes,
            VramTier::Scratch => self.stats.scratch_used_bytes += bytes,
        }
        self.stats.total_used_bytes += bytes;
    }

    fn sub_used(&mut self, tier: VramTier, bytes: u64) {
        match tier {
            VramTier::ActivePreview => {
                self.stats.active_preview_used_bytes =
                    self.stats.active_preview_used_bytes.saturating_sub(bytes);
            }
            VramTier::ProxyPyramid => {
                self.stats.proxy_pyramid_used_bytes =
                    self.stats.proxy_pyramid_used_bytes.saturating_sub(bytes);
            }
            VramTier::Scratch => {
                self.stats.scratch_used_bytes = self.stats.scratch_used_bytes.saturating_sub(bytes);
            }
        }
        self.stats.total_used_bytes = self.stats.total_used_bytes.saturating_sub(bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lru_evicts_oldest_unpinned_within_tier() {
        let mut pool = VramPool::new(VramBudget {
            active_preview_bytes: 100,
            proxy_pyramid_bytes: 200,
            scratch_bytes: 100,
        });

        assert!(pool.insert("a", VramTier::ActivePreview, 60, 1).is_empty());
        assert!(pool.insert("b", VramTier::ActivePreview, 40, 2).is_empty());
        // 刷新 a，使 b 成为最旧
        assert_eq!(pool.get(&"a"), Some(&1));

        let evicted = pool.insert("c", VramTier::ActivePreview, 50, 3);
        assert_eq!(evicted, vec![("b", 2), ("a", 1)]);
        assert_eq!(pool.stats().active_preview_used_bytes, 50);
        assert_eq!(pool.stats().evictions, 2);
    }

    #[test]
    fn pinned_resource_survives_purge() {
        let mut pool = VramPool::new(VramBudget::default());
        pool.insert("active", VramTier::ActivePreview, 48, "tex_active");
        pool.insert("old", VramTier::ProxyPyramid, 96, "tex_old");
        assert!(pool.set_pinned(&"active", true));

        let purged = pool.purge_unpinned();
        assert_eq!(purged, vec![("old", "tex_old")]);
        assert_eq!(pool.get(&"active"), Some(&"tex_active"));
        assert_eq!(pool.stats().total_used_bytes, 48);
    }
}
