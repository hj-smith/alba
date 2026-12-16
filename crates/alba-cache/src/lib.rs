//! 预览缓存。快速指纹只供浏览，正式身份始终来自全部原片字节。
use alba_model::{AlbaError, AssetId, Result};
use image::{
    ImageEncoder, RgbImage,
    codecs::{jpeg::JpegEncoder, webp::WebPEncoder},
};
use lru::LruCache;
use std::{
    fs::{self, File},
    hash::Hash,
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex, mpsc},
    time::UNIX_EPOCH,
};
use tempfile::NamedTempFile;
use twox_hash::XxHash3_64;

/// 前 64 KiB、长度和纳秒修改时间的 XXH3-64。
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct FastFileKey(pub u64);
impl FastFileKey {
    /// 只读前缀与文件属性。
    pub fn from_path(path: &Path) -> Result<Self> {
        let read = || -> std::io::Result<Self> {
            let file = File::open(path)?;
            let meta = file.metadata()?;
            let time = match meta.modified()?.duration_since(UNIX_EPOCH) {
                Ok(d) => d.as_nanos() as i128,
                Err(e) => -(e.duration().as_nanos() as i128),
            };
            let mut buf = Vec::with_capacity(65536 + 24);
            file.take(65536).read_to_end(&mut buf)?;
            buf.extend(meta.len().to_le_bytes());
            buf.extend(time.to_le_bytes());
            Ok(Self(XxHash3_64::oneshot(&buf)))
        };
        read().map_err(|e| AlbaError::io(path, e))
    }
}

/// 在调用方指定的有界线程池上补算完整 BLAKE3。
pub fn asset_id_async(pool: &rayon::ThreadPool, path: PathBuf) -> mpsc::Receiver<Result<AssetId>> {
    let (tx, rx) = mpsc::sync_channel(1);
    pool.spawn(move || {
        let result = File::open(&path)
            .and_then(|file| {
                let mut hash = blake3::Hasher::new();
                hash.update_reader(file)?;
                Ok(AssetId::from_hash(hash.finalize()))
            })
            .map_err(|e| AlbaError::io(path, e));
        let _ = tx.send(result);
    });
    rx
}

/// 值持有的堆缓冲容量，单位字节。
pub trait ByteCost {
    /// 缓冲区实际分配的字节数。
    fn byte_cost(&self) -> usize;
}
impl<T> ByteCost for Vec<T> {
    fn byte_cost(&self) -> usize {
        self.capacity() * size_of::<T>()
    }
}
impl ByteCost for RgbImage {
    fn byte_cost(&self) -> usize {
        self.as_raw().capacity()
    }
}
impl ByteCost for alba_model::ImageF32 {
    fn byte_cost(&self) -> usize {
        self.data.byte_cost()
    }
}
struct Index<K, V> {
    entries: LruCache<K, V>,
    used: u64,
}
impl<K: Hash + Eq, V> Default for Index<K, V> {
    fn default() -> Self {
        Self {
            entries: LruCache::unbounded(),
            used: 0,
        }
    }
}

/// 并发 LRU，取出的 Arc 可跨越淘汰继续使用。
pub struct MemoryLruCache<K, V = Vec<u8>> {
    limit: u64,
    state: Mutex<Index<K, Arc<V>>>,
}
impl<K: Hash + Eq, V: ByteCost> MemoryLruCache<K, V> {
    /// 按字节设置预算。
    pub fn new(limit: u64) -> Self {
        Self {
            limit,
            state: Mutex::default(),
        }
    }
    /// 获取共享缓冲并更新最近使用顺序。
    pub fn get(&self, key: &K) -> Option<Arc<V>> {
        self.state
            .lock()
            .expect("缓存互斥")
            .entries
            .get(key)
            .cloned()
    }
    /// 替换已有值，超预算的单个对象不驻留。
    pub fn insert(&self, key: K, value: V) {
        let size = value.byte_cost() as u64;
        let mut state = self.state.lock().expect("缓存互斥");
        if let Some(old) = state.entries.pop(&key) {
            state.used -= old.byte_cost() as u64
        }
        if size == 0 || size > self.limit {
            return;
        }
        while state.used > self.limit - size {
            let (_, old) = state.entries.pop_lru().expect("非零占用至少有一项");
            state.used -= old.byte_cost() as u64;
        }
        state.entries.put(key, Arc::new(value));
        state.used += size;
    }
    /// 在缓存中仍有引用的缓冲字节。
    pub fn used_bytes(&self) -> u64 {
        self.state.lock().expect("缓存互斥").used
    }
}

/// 缩略图和暗房预览的最长边。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SizeTier {
    /// 512 像素，无损 WebP。
    Grid,
    /// 2560 像素，JPEG。
    Large,
}
impl SizeTier {
    /// 像素上限，小图不放大。
    pub fn edge(self) -> u32 {
        match self {
            Self::Grid => 512,
            Self::Large => 2560,
        }
    }
}
/// 每一层都包含配方和渲染器版本，防止跨版本复用。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PreviewKey {
    /// 原片快速指纹。
    pub fast_key: FastFileKey,
    /// 配方内容散列。
    pub recipe_hash: [u8; 32],
    /// 显示档位。
    pub size_tier: SizeTier,
    /// 渲染器版本。
    pub renderer_version: u32,
}
impl PreviewKey {
    fn filename(self) -> String {
        let mut h = blake3::Hasher::new();
        h.update(&self.fast_key.0.to_le_bytes())
            .update(&self.recipe_hash)
            .update(&self.size_tier.edge().to_le_bytes())
            .update(&self.renderer_version.to_le_bytes());
        format!("{}.alba-preview", h.finalize().to_hex())
    }
}

/// 每个缓存根目录共享一个实例。条目为 8 字节小端 XXH3 后接 WebP 或 JPEG。
pub struct DiskPreviewCache {
    root: PathBuf,
    quota: u64,
    index: Mutex<Index<String, u64>>,
}
impl DiskPreviewCache {
    /// 默认 10 GiB。
    pub const DEFAULT_QUOTA: u64 = 10 << 30;
    /// 打开缓存，按修改时间重建淘汰顺序，清理超额条目。
    pub fn new(root: &Path, quota: u64) -> Result<Self> {
        let scan = || -> std::io::Result<_> {
            fs::create_dir_all(root)?;
            let mut files = vec![];
            for entry in fs::read_dir(root)? {
                let entry = entry?;
                let name = entry.file_name().to_string_lossy().into_owned();
                if let Some(id) = name.strip_suffix(".alba-preview")
                    && id.len() == 64
                    && id.bytes().all(|x| x.is_ascii_hexdigit())
                    && entry.file_type()?.is_file()
                {
                    let meta = entry.metadata()?;
                    files.push((meta.modified()?, name, meta.len()));
                }
            }
            Ok(files)
        };
        let mut files = scan().map_err(|e| AlbaError::io(root, e))?;
        files.sort_unstable();
        let mut index = Index::default();
        for (_, key, size) in files {
            index.entries.put(key, size);
            index.used += size
        }
        let mut cache = Self {
            root: root.into(),
            quota,
            index: Mutex::new(index),
        };
        Self::trim(root, quota, cache.index.get_mut().expect("新建索引"))?;
        Ok(cache)
    }
    fn trim(root: &Path, quota: u64, index: &mut Index<String, u64>) -> Result<()> {
        while index.used > quota {
            let (name, &size) = index.entries.peek_lru().expect("非零占用至少有一项");
            let path = root.join(name);
            if let Err(e) = fs::remove_file(&path)
                && e.kind() != std::io::ErrorKind::NotFound
            {
                return Err(AlbaError::io(path, e));
            }
            index.entries.pop_lru();
            index.used -= size;
        }
        Ok(())
    }
    /// 当前磁盘条目总字节，含校验头。
    pub fn used_bytes(&self) -> u64 {
        self.index.lock().expect("缓存索引互斥").used
    }
    /// 校验后解码。不存在或已损坏时返回未命中。
    pub fn get(&self, key: PreviewKey) -> Result<Option<RgbImage>> {
        let name = key.filename();
        if self
            .index
            .lock()
            .expect("缓存索引互斥")
            .entries
            .get(&name)
            .is_none()
        {
            return Ok(None);
        }
        let path = self.root.join(name);
        let bytes = match fs::read(&path) {
            Ok(v) => v,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(AlbaError::io(path, e)),
        };
        let Some((check, data)) = bytes.split_at_checked(8) else {
            return Ok(None);
        };
        if XxHash3_64::oneshot(data).to_le_bytes() != check {
            return Ok(None);
        }
        Ok(image::load_from_memory(data)
            .ok()
            .map(|img| img.into_rgb8()))
    }
    /// 缺图时才调用显影函数，缩放并原子写入。首次返回缩放后的原图。
    pub fn get_or_render(
        &self,
        key: PreviewKey,
        render: impl FnOnce() -> Result<RgbImage>,
    ) -> Result<RgbImage> {
        if let Some(img) = self.get(key)? {
            return Ok(img);
        }
        let img = render()?;
        let edge = key.size_tier.edge();
        let (w, h) = img.dimensions();
        let long = w.max(h);
        let scale =
            |v: u32| ((v as u64 * edge as u64 + long as u64 / 2) / long as u64).max(1) as u32;
        let img = if long > edge {
            use fast_image_resize::{
                FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer,
                images::{Image, ImageRef},
            };

            let src = ImageRef::new(w, h, img.as_raw(), PixelType::U8x3)
                .map_err(|e| AlbaError::Store(e.to_string()))?;
            let mut dst = Image::new(scale(w), scale(h), PixelType::U8x3);
            let options =
                ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Bilinear));
            Resizer::new()
                .resize(&src, &mut dst, &options)
                .map_err(|e| AlbaError::Store(e.to_string()))?;
            RgbImage::from_raw(scale(w), scale(h), dst.into_vec())
                .expect("U8x3 目标尺寸由缩放器分配")
        } else {
            img
        };
        let mut buf = vec![];
        let (w, h) = img.dimensions();
        match key.size_tier {
            SizeTier::Grid => WebPEncoder::new_lossless(&mut buf).write_image(
                &img,
                w,
                h,
                image::ExtendedColorType::Rgb8,
            ),
            SizeTier::Large => JpegEncoder::new_with_quality(&mut buf, 92).encode_image(&img),
        }
        .map_err(|e| AlbaError::Store(e.to_string()))?;
        self.commit(key, &buf)?;
        Ok(img)
    }
    fn commit(&self, key: PreviewKey, data: &[u8]) -> Result<()> {
        let size = data.len() as u64 + 8;
        if size > self.quota {
            return Ok(());
        }
        let name = key.filename();
        let path = self.root.join(&name);
        let io = |e| AlbaError::io(&path, e);
        let mut file = NamedTempFile::new_in(&self.root).map_err(io)?;
        file.write_all(&XxHash3_64::oneshot(data).to_le_bytes())
            .map_err(io)?;
        file.write_all(data).map_err(io)?;
        file.as_file().sync_all().map_err(io)?;
        let mut index = self.index.lock().expect("缓存索引互斥");
        file.persist(&path).map_err(|e| io(e.error))?;
        index.used += size;
        if let Some(old) = index.entries.put(name, size) {
            index.used -= old
        }
        Self::trim(&self.root, self.quota, &mut index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lru_capacity_replacement_and_eviction() {
        let cache = MemoryLruCache::new(12);
        cache.insert(1, Vec::<u16>::with_capacity(4));
        cache.insert(2, vec![1; 2]);
        let keep = cache.get(&1).unwrap();
        cache.insert(3, vec![1; 2]);
        assert!(cache.get(&2).is_none());
        cache.insert(1, vec![1; 7]);
        assert_eq!(keep.capacity(), 4);
        assert_eq!(cache.used_bytes(), 4);
    }
    #[test]
    fn corrupt_entry_regenerated_and_quota_survives_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let cache = DiskPreviewCache::new(root, 1024 * 1024).unwrap();
        let k = PreviewKey {
            fast_key: FastFileKey(1),
            recipe_hash: [2; 32],
            size_tier: SizeTier::Grid,
            renderer_version: 1,
        };
        let render = || Ok(RgbImage::new(1024, 512));
        assert_eq!(
            cache.get_or_render(k, render).unwrap().dimensions(),
            (512, 256)
        );
        let size = cache.used_bytes();
        fs::write(root.join(k.filename()), b"broken").unwrap();
        assert!(cache.get(k).unwrap().is_none());
        cache.get_or_render(k, render).unwrap();
        assert_eq!(cache.used_bytes(), size);
        let cache = DiskPreviewCache::new(root, size).unwrap();
        let next = PreviewKey {
            renderer_version: 2,
            ..k
        };
        cache.get_or_render(next, render).unwrap();
        assert!(cache.get(k).unwrap().is_none());
        assert!(cache.get(next).unwrap().is_some());
        assert_eq!(DiskPreviewCache::new(root, 0).unwrap().used_bytes(), 0);
    }
}
