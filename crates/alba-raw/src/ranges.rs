//! FlashRaw 校验绝对条带偏移，需要保留文件地址空间；空白区不从磁盘读入。
//! 只装入 TIFF 目录、外置元数据和 JPEG 帧头，不遍历 CFA 条带/瓦片。
use super::*;
use flashraw::low_level::core::tiff::{tags, type_size};
use std::io::{self, Read, Seek, SeekFrom};

const HEAD: usize = 512 * 1024;
const BLOCK: usize = 16 * 1024;

pub(super) fn inspect<T>(
    path: &Path,
    f: impl FnOnce(&FlashRaw<'_>, &mut File) -> Result<T>,
) -> Result<T> {
    let mut file = File::open(path).map_err(|e| AlbaError::io(path, e))?;
    let len = file.metadata().map_err(|e| AlbaError::io(path, e))?.len() as usize;
    let bytes = metadata(&mut file, len).map_err(|e| AlbaError::io(path, e))?;
    let raw = FlashRaw::open(bytes).map_err(decode_error)?;
    f(&raw, &mut file)
}

pub(super) fn preview(file: &mut File, path: &Path, p: &PreviewInfo) -> Result<Vec<u8>> {
    let mut bytes = vec![0; p.length as usize];
    file.seek(SeekFrom::Start(p.offset))
        .and_then(|_| file.read_exact(&mut bytes))
        .map_err(|e| AlbaError::io(path, e))?;
    Ok(bytes)
}

fn metadata(file: &mut (impl Read + Seek), len: usize) -> io::Result<Vec<u8>> {
    let mut buf = vec![0; len];
    let head = len.min(HEAD);
    file.read_exact(&mut buf[..head])?;
    let le = match buf.get(..4) {
        Some(b"II*\0") => true,
        Some(b"MM\0*") => false,
        _ => return Ok(buf),
    };
    let mut spans = std::iter::once(0..head).collect::<Vec<_>>();
    let mut load = |buf: &mut [u8], start: usize, n: usize| -> io::Result<()> {
        let end = start.saturating_add(n).min(len);
        if start >= end || spans.iter().any(|r| r.start <= start && end <= r.end) {
            return Ok(());
        }
        let end = end.max((start + BLOCK).min(len));
        file.seek(SeekFrom::Start(start as u64))?;
        file.read_exact(&mut buf[start..end])?;
        spans.push(start..end);
        Ok(())
    };
    let short = |b: &[u8]| {
        if le {
            u16::from_le_bytes([b[0], b[1]])
        } else {
            u16::from_be_bytes([b[0], b[1]])
        }
    };
    let long = |b: &[u8]| {
        let a = [b[0], b[1], b[2], b[3]];
        (if le {
            u32::from_le_bytes(a)
        } else {
            u32::from_be_bytes(a)
        }) as usize
    };
    if len < 8 {
        return Ok(buf);
    }
    let mut pending = vec![long(&buf[4..])];
    let mut visited = std::collections::HashSet::new();
    while let Some(off) = pending.pop() {
        if off == 0 || off + 6 > len || !visited.insert(off) {
            continue;
        }
        load(&mut buf, off, 2)?;
        let end = off + 2 + 12 * short(&buf[off..]) as usize;
        if end + 4 > len {
            continue;
        }
        load(&mut buf, off, end + 4 - off)?;
        pending.push(long(&buf[end..]));
        let mut strip = None;
        let mut jpeg = None;
        let mut photo = 0;
        let mut compression = 0;
        for i in (off + 2..end).step_by(12) {
            let tag = short(&buf[i..]);
            let ty = short(&buf[i + 2..]);
            let count = long(&buf[i + 4..]);
            let size = count * type_size(ty);
            let addr = long(&buf[i + 8..]);
            let value = if ty == 3 {
                short(&buf[i + 8..]) as usize
            } else {
                addr
            };
            if size > 4 && addr + size <= len && tag != 50828 {
                load(&mut buf, addr, size)?;
            }
            match tag {
                tags::SUB_IFDS | tags::EXIF_IFD | tags::GPS_IFD if count == 1 => {
                    pending.push(value)
                }
                tags::SUB_IFDS if size == 4 * count && addr + size <= len => pending.extend(
                    buf[addr..addr + size]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|b| long(b)),
                ),
                tags::JPEG_INTERCHANGE_FORMAT => jpeg = Some(value),
                tags::STRIP_OFFSETS if count == 1 => strip = Some(value),
                tags::PHOTOMETRIC => photo = value,
                tags::COMPRESSION => compression = value,
                _ => {}
            }
        }
        if matches!(compression, 6 | 7 | 99) && !matches!(photo, 32803 | 34892) {
            jpeg = jpeg.or(strip)
        }
        if let Some(offset) = jpeg {
            load(&mut buf, offset, BLOCK)?;
        }
    }
    Ok(buf)
}

#[test]
fn distant_preview_header_skips_sensor_payload() {
    use std::io::Cursor;
    let mut data = vec![0; 8 << 20];
    data[..10].copy_from_slice(b"II*\0\x08\0\0\0\x01\0");
    data[10..18].copy_from_slice(b"\x01\x02\x04\0\x01\0\0\0");
    let offset = 7 << 20;
    data[18..22].copy_from_slice(&(offset as u32).to_le_bytes());
    data[HEAD..].fill(0x88);
    data[offset..offset + 2].copy_from_slice(&[255, 216]);
    let buf = metadata(&mut Cursor::new(&data), data.len()).unwrap();
    assert_eq!(&buf[offset..offset + 2], &[255, 216]);
    assert!(buf[HEAD..offset].iter().all(|&v| v == 0));
    assert_eq!(buf[offset + BLOCK], 0);
}

#[test]
fn raw_probe_and_decode_readonly() {
    let Some(dir) = std::env::var_os("ALBA_VERIFY_RAW_DIR") else {
        return;
    };

    for name in ["DSC_1583.NEF", "DJI_20250829102350_0145_D.DNG"] {
        let path = Path::new(&dir).join(name);
        let now = std::time::Instant::now();
        let info = FlashRawDecoder.probe(&path).unwrap();
        println!(
            "{name} probe={:?} {} {} {:?} {:?} {:?} {:?} {:?} {:?}",
            now.elapsed(),
            info.make,
            info.model,
            info.lens,
            info.capture_time,
            info.f_number,
            info.exposure_time_s,
            info.focal_length_mm,
            info.iso
        );
        let p = FlashRawDecoder.extract_preview(&path).unwrap().unwrap();
        let now = std::time::Instant::now();
        let frame = FlashRawDecoder.decode(&path).unwrap();
        println!(
            "decode={:?}, jpeg={}x{}, baseline={:?}",
            now.elapsed(),
            p.width,
            p.height,
            info.extra.get("baseline_exposure_ev")
        );
        assert_eq!(info.capture_time, frame.info.capture_time);
        assert_eq!(
            info.extra.get("preview_offset"),
            frame.info.extra.get("preview_offset")
        );
        assert_eq!(
            info.extra.get("opcode_list3"),
            frame.info.extra.get("opcode_list3")
        );
        open(&path, |raw| {
            let preview = jpeg(raw).unwrap();
            assert_eq!(raw.preview_bytes(preview).unwrap(), p.jpeg);
            Ok(())
        })
        .unwrap();
    }
}
