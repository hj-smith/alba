use super::*;
use std::io::Write;

#[derive(Debug)]
pub(in crate::providers::executor) struct Image {
    pub bytes: Vec<u8>,
    pub mime: &'static str,
    pub width: u32,
    pub height: u32,
}

impl Image {
    fn parse(bytes: Vec<u8>) -> Option<Self> {
        let (mime, width, height) = header(&bytes)?;
        (width > 0 && height > 0).then_some(Self {
            bytes,
            mime,
            width,
            height,
        })
    }

    pub fn persist(&self, dir: &Path, task: &Path) -> Result<PathBuf> {
        fs::create_dir_all(dir)?;
        let stem = format!("alba_codex_{}", task.file_name().unwrap().to_string_lossy());
        let ext = match self.mime {
            "image/jpeg" => "jpg",
            "image/webp" => "webp",
            _ => "png",
        };
        let target = dir.join(format!("{stem}.{ext}"));
        let temp = dir.join(format!(".{stem}.tmp"));
        let mut file = fs::File::create_new(&temp)?;
        let result = (|| {
            file.write_all(&self.bytes)?;
            file.sync_all()?;
            drop(file);
            fs::rename(&temp, &target)
        })();
        if result.is_err() {
            let _ = fs::remove_file(&temp);
        }
        result?;
        Ok(target)
    }
}

pub(super) fn header(b: &[u8]) -> Option<(&'static str, u32, u32)> {
    if b.starts_with(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR")
        && b.len() >= 45
        && b.ends_with(b"IEND\xae\x42\x60\x82")
    {
        let be = |i| Some(u32::from_be_bytes(b.get(i..i + 4)?.try_into().ok()?));
        return Some(("image/png", be(16)?, be(20)?));
    }
    if b.starts_with(b"\xff\xd8\xff") && b.ends_with(b"\xff\xd9") {
        let mut i = 2;
        while b.get(i) == Some(&0xff) {
            while b.get(i) == Some(&0xff) {
                i += 1;
            }
            let marker = *b.get(i)?;
            i += 1;
            match marker {
                0xd9 | 0xda => return None,
                0x01 | 0xd0..=0xd8 => continue,
                _ => {}
            }
            let size = u16::from_be_bytes(b.get(i..i + 2)?.try_into().ok()?) as usize;
            if size < 2 {
                return None;
            }
            let segment = b.get(i..i + size)?;
            if matches!(marker, 0xc0..=0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf) && size >= 8
            {
                let be = |i: usize| u16::from_be_bytes([segment[i], segment[i + 1]]) as u32;
                return Some(("image/jpeg", be(5), be(3)));
            }
            i += size;
        }
    }
    if b.starts_with(b"RIFF") && b.get(8..12)? == b"WEBP" {
        let le = |i| Some(u32::from_le_bytes(b.get(i..i + 4)?.try_into().ok()?));
        if u64::from(le(4)?) + 8 > b.len() as u64 {
            return None;
        }
        let (w, h) = match b.get(12..16)? {
            b"VP8X" => ((le(24)? & 0xff_ffff) + 1, (le(26)? >> 8) + 1),
            b"VP8L" if *b.get(20)? == 0x2f => {
                let packed = le(21)?;
                ((packed & 0x3fff) + 1, ((packed >> 14) & 0x3fff) + 1)
            }
            b"VP8 " if b.get(23..26)? == b"\x9d\x01\x2a" => {
                (le(26)? & 0x3fff, (le(26)? >> 16) & 0x3fff)
            }
            _ => return None,
        };
        return Some(("image/webp", w, h));
    }
    None
}

fn image_name(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "png" | "jpg" | "jpeg" | "webp"
            )
        })
}

fn payload(value: &Value, read: &impl Fn(&Path) -> Option<Image>) -> Option<Image> {
    if let Some(array) = value.as_array() {
        return array.iter().rev().find_map(|v| payload(v, read));
    }
    let map = value.as_object()?;
    for key in ["image_base64", "b64_json", "result"] {
        if let Some(raw) = map.get(key).and_then(Value::as_str) {
            let data = raw.split_once(";base64,").map_or(raw, |(_, s)| s);
            if let Ok(bytes) = base64::engine::general_purpose::STANDARD.decode(data.trim())
                && let Some(image) = Image::parse(bytes)
            {
                return Some(image);
            }
        }
    }
    if let Some(raw) = map.get("result").and_then(Value::as_str)
        && image_name(Path::new(raw))
        && let Some(image) = read(Path::new(raw))
    {
        return Some(image);
    }
    for key in ["saved_path", "path", "file_path", "output_path"] {
        if let Some(path) = map.get(key).and_then(Value::as_str)
            && let Some(image) = read(Path::new(path))
        {
            return Some(image);
        }
    }
    ["result", "output", "data", "images", "image"]
        .iter()
        .filter_map(|key| map.get(*key))
        .find_map(|v| payload(v, read))
}

fn failure(item: &Value) -> Option<String> {
    match &item["error"] {
        Value::Null | Value::Bool(false) => {}
        Value::String(s) if s.trim().is_empty() => {}
        Value::Object(map) if map.is_empty() => {}
        Value::Array(items) if items.is_empty() => {}
        err => {
            return Some(
                err["message"]
                    .as_str()
                    .or(err.as_str())
                    .map_or_else(|| err.to_string(), str::to_owned),
            );
        }
    }
    item["status"]
        .as_str()
        .filter(|s| {
            matches!(
                s.to_ascii_lowercase().as_str(),
                "failed" | "error" | "cancelled" | "canceled"
            )
        })
        .map(str::to_owned)
}

fn completed(event: &Value, item: &Value) -> bool {
    if matches!(
        event["type"].as_str(),
        Some("item.started" | "item.updated")
    ) {
        return false;
    }
    item["status"]
        .as_str()
        .or(event["status"].as_str())
        .map_or_else(
            || {
                matches!(
                    event["type"].as_str(),
                    Some("item.completed" | "image_generation" | "image_generation_call")
                )
            },
            |status| {
                matches!(
                    status.to_ascii_lowercase().as_str(),
                    "completed" | "success" | "succeeded" | "done"
                )
            },
        )
}

pub(in crate::providers::executor) fn message_text(event: &Value) -> Option<&str> {
    let item = event.get("item").unwrap_or(event);
    if failure(item).is_some() || failure(event).is_some() {
        return None;
    }
    item["text"].as_str()
}

fn read_output(task: &TaskFiles, since: SystemTime, path: &Path) -> Option<Image> {
    let path = task.dir.join(path).canonicalize().ok()?;
    if task
        .images
        .iter()
        .any(|p| p.canonicalize().as_ref().ok() == Some(&path))
    {
        return None;
    }
    if !path.starts_with(task.dir.canonicalize().ok()?) {
        let generated = home()?.join("generated_images").canonicalize().ok()?;
        if !path.starts_with(generated) || path.metadata().ok()?.modified().ok()? < since {
            return None;
        }
    }
    Image::parse(fs::read(path).ok()?)
}

pub(in crate::providers::executor) fn recover(
    workspace: Option<(&TaskFiles, SystemTime)>,
    events: &[Value],
    note: &str,
) -> std::result::Result<Option<Image>, String> {
    let read = |path: &Path| {
        let (task, since) = workspace?;
        read_output(task, since, path)
    };
    // 逆序处理：只有同一种工具在失败后确实产出了可读图像，才算重试成功。
    let mut succeeded = Vec::new();
    let mut result = None;
    for event in events.iter().rev() {
        let Some(kind) = image_event(event) else {
            continue;
        };
        if succeeded.contains(&kind) {
            continue;
        }
        let item = event.get("item").unwrap_or(event);
        if let Some(reason) = failure(item).or_else(|| failure(event)) {
            return Err(format!("Codex 生图失败：{reason}"));
        }
        if event["type"] == "item.failed" {
            return Err("Codex 生图失败：工具调用未完成".into());
        }
        if completed(event, item)
            && let Some(image) = payload(item, &read)
        {
            succeeded.push(kind);
            result.get_or_insert(image);
        }
    }
    if result.is_some() || workspace.is_none() {
        return Ok(result);
    }
    for ext in ["png", "jpg", "jpeg", "webp"] {
        if let Some(image) = read(Path::new(&format!("alba_codex_output.{ext}"))) {
            return Ok(Some(image));
        }
    }
    let lower = note.to_ascii_lowercase();
    if [
        "unable",
        "failed",
        "cannot",
        "can't",
        "could not",
        "couldn't",
        "not generated",
        "unsuccessful",
        "was not able",
        "did not generate",
        "未能",
        "不支持",
        "未完成",
        "no image",
        "refused",
        "cancelled",
        "失败",
        "无法",
        "未生成",
        "没有生成",
        "不能",
        "取消",
        "拒绝",
    ]
    .iter()
    .any(|word| lower.contains(word))
    {
        return Ok(None);
    }
    for token in note.split([
        '\n', '\r', '"', '\'', '\x60', '(', ')', '<', '>', '[', ']', '：', '。', '，',
    ]) {
        for part in std::iter::once(token.trim()).chain(token.split_whitespace()) {
            let path = Path::new(part.trim_end_matches(['.', ',', ';']));
            if image_name(path)
                && let Some(image) = read(path)
            {
                return Ok(Some(image));
            }
        }
    }
    Ok(None)
}
