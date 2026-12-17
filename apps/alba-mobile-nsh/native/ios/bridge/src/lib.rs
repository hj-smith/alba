use nsh_core::prelude::*;
use std::{fs, path::PathBuf};

#[cfg(target_os = "ios")]
fn group() -> Result<PathBuf, String> {
    use std::ffi::{CStr, c_char};
    unsafe extern "C" {
        fn alba_group_path() -> *mut c_char;
        fn alba_free_path(path: *mut c_char);
    }
    // NSFileManager owns the NSURL. The bridge returns a strdup of its path.
    unsafe {
        let path = alba_group_path();
        if path.is_null() {
            return Err("暂时读不到分享的照片，请从相册选图".into());
        }
        let name = CStr::from_ptr(path).to_string_lossy().into_owned();
        alba_free_path(path);
        Ok(PathBuf::from(name))
    }
}

#[cfg(not(target_os = "ios"))]
fn group() -> Result<PathBuf, String> {
    Err("只有 iPhone 支持从分享菜单收图".into())
}

fn transfer(dir: PathBuf, dest: PathBuf) -> std::io::Result<()> {
    fs::create_dir_all(&dest)?;
    if !dir.try_exists()? {
        return Ok(());
    }
    for entry in fs::read_dir(dir)? {
        let item = entry?;
        let name = item.file_name();
        let path = item.path();
        if !item.file_type()?.is_file() || path.extension().is_none_or(|s| s != "jpg") {
            continue;
        }
        let target = dest.join(name);
        let temp = target.with_extension("part");
        fs::copy(&path, &temp)?;
        fs::rename(temp, target)?;
        fs::remove_file(path)?;
    }
    Ok(())
}

#[module]
pub struct Inbox;

#[module]
impl Inbox {
    pub fn collect() -> Result<bool, String> {
        let dir = nsh_core::data_dir().ok_or("应用数据目录不可用")?;
        transfer(group()?.join("Alba"), dir.join("incoming")).map_err(|e| e.to_string())?;
        Ok(true)
    }
}

#[native_module("alba-inbox")]
fn native(registry: &mut Registry) {
    registry.module::<Inbox>();
}
