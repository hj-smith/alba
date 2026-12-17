//! 用法见验收报告。原片目录、独立校验目录、sRGB 配置文件均只读。
use alba_cache::*;
use alba_export::*;
use alba_model::{AlbaError, RawDecoder, SensorLayout};
use alba_raw::{FlashRawDecoder, Operation, highlight_mask_threshold, opcode_list3};
use image::{ImageDecoder, RgbImage};
use little_exif::{exif_tag::ExifTag, metadata::Metadata};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    hint::black_box,
    io::Cursor,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicUsize, Ordering::SeqCst},
        mpsc,
    },
    time::{Duration, Instant},
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.
}
fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}
fn hash(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}
fn read(path: PathBuf) -> Result<Value> {
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}

fn direct(path: &Path) -> Result<f64> {
    use flashraw::{DecodeOptions, FlashRaw, OutputFormat};
    let t = Instant::now();
    let file = fs::File::open(path)?;
    // SAFETY: 原片在本次只读测试期间不改写，映射只活到本次调用结束。
    let map = unsafe { memmap2::Mmap::map(&file) }?;
    let raw = FlashRaw::open(&map[..])?;
    let image = raw.decode_raw_image(&DecodeOptions::new(OutputFormat::RawU16))?;
    black_box(&image);
    Ok(ms(t))
}

fn raw(root: &Path, reference: &Path) -> Result<()> {
    let oracle = read(reference.join("oracle.json"))?;
    let meta = read(reference.join("metadata.json"))?;
    for (name, threshold, count) in [
        ("E009.NEF", 16383, 0),
        ("E045.NEF", 16302, 8278938),
        ("E004.DNG", 62400, 24598),
        ("E006.DNG", 62400, 20668),
        ("E002.DNG", 62400, 0),
        ("E005.DNG", 65472, 0),
    ] {
        let path = root.join(name);
        let reference = &oracle["files"][name];
        let m = &meta[name];
        let file = fs::metadata(&path)?;
        assert_eq!(hash(&fs::read(&path)?), reference["sha256"]);
        let decoder = FlashRawDecoder;
        let mut probe = vec![];
        let mut preview = vec![];
        let mut decode = vec![];
        let mut baseline = vec![];
        for round in 0..6 {
            let t = Instant::now();
            let info = decoder.probe(&path)?;
            if round > 0 {
                probe.push(ms(t))
            }
            let t = Instant::now();
            let jpg = decoder.extract_preview(&path)?.unwrap();
            if round > 0 {
                preview.push(ms(t))
            }
            if round % 2 == 0 {
                let time = direct(&path)?;
                if round > 0 {
                    baseline.push(time)
                }
            }
            let t = Instant::now();
            let frame = decoder.decode(&path)?;
            if round > 0 {
                decode.push(ms(t))
            }
            if round % 2 == 1 {
                baseline.push(direct(&path)?)
            }
            if round != 5 {
                continue;
            }
            let SensorLayout::Cfa { colors, .. } = &info.layout else {
                panic!()
            };
            assert_eq!(json!(colors), m["phase"]);
            assert_eq!(info.model, m["Model"]);
            assert_eq!(info.orientation, if name == "E009.NEF" { 8 } else { 1 });
            assert_eq!(info.bits_per_sample, m["bits"]);
            assert_eq!(
                json!(info.black_level.map(|x| x as u32)),
                reference["black"]
            );
            assert_eq!(info.white_level[0] as u32, reference["white"]);
            assert_eq!(info.white_level, frame.info.white_level);
            assert_eq!(info.extra["preview_offset"], m["jpeg"]["offset"]);
            assert_eq!(info.extra["preview_length"], m["jpeg"]["bytes"]);
            assert_eq!(json!([jpg.width, jpg.height]), m["jpeg"]["wh"]);
            assert_eq!(hash(&jpg.jpeg), m["jpeg"]["sha256"]);
            assert_eq!(
                hash(bytemuck::cast_slice(&frame.data)),
                reference["cfa_sha256"]
            );
            assert_eq!(frame.data.len(), info.width as usize * info.height as usize);
            assert_eq!(highlight_mask_threshold(&frame.info), threshold);
            assert_eq!(
                frame.data.iter().filter(|&&x| x >= threshold).count(),
                count
            );
            let ops = opcode_list3(&info)?;
            let tag = decoder.opcode_list3_bytes(&path)?;
            assert_eq!(json!(tag), m["list3"]);
            assert_eq!(ops, opcode_list3(&frame.info)?);
            assert_eq!(info.has_warp_rectilinear, m["warp"].is_object());
            let warp = if let Some(op) = ops.first() {
                let Operation::WarpRectilinear { planes, center } = &op.operation else {
                    panic!()
                };
                assert_eq!(json!(center), m["warp"]["center"]);
                assert_eq!(planes.len(), 3);
                for (i, p) in planes.iter().enumerate() {
                    assert_eq!(
                        json!([p.radial.as_slice(), p.tangential.as_slice()].concat()),
                        m["warp"]["planes"][i]
                    );
                }
                format!(
                    "3x {:?} {:?} center={center:?}",
                    planes[0].radial, planes[0].tangential
                )
            } else {
                assert!(!info.has_warp_rectilinear);
                "-".to_string()
            };
            let phase: String = colors.iter().map(|x| b"RGB"[*x as usize] as char).collect();
            println!(
                "{name} {} {}x{} {phase} {}bit orientation={} black={} white={} peak={} threshold={threshold} clipped={count} warp={warp}",
                info.model,
                info.width,
                info.height,
                info.bits_per_sample,
                info.orientation,
                info.black_level[0],
                info.white_level[0],
                frame.info.extra["saturation_peak"]
            );
            println!(
                "  jpeg={}x{} @{}+{} probe={:.3}ms preview={:.3}ms decode={:.2}ms runs_ms={decode:.2?}",
                jpg.width,
                jpg.height,
                info.extra["preview_offset"],
                jpg.jpeg.len(),
                median(probe.clone()),
                median(preview.clone()),
                median(decode.clone())
            );
            println!(
                "  direct_flashraw={:.2}ms runs_ms={baseline:.2?}",
                median(baseline.clone())
            );
        }
        assert_eq!(file.modified()?, fs::metadata(&path)?.modified()?);
        assert_eq!(hash(&fs::read(&path)?), reference["sha256"]);
    }
    println!(
        "6/6 original SHA256 before/after + mtime + CFA SHA256 + JPEG SHA256 + metadata + thresholds + tag51022 + warp OK"
    );
    Ok(())
}

fn cache(root: &Path, dir: &Path) -> Result<()> {
    let path = root.join("E009.NEF");
    let t = Instant::now();
    let key = FastFileKey::from_path(&path)?;
    let fast = ms(t);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
    let t = Instant::now();
    let id = asset_id_async(&pool, path.clone()).recv()??;
    println!(
        "E009.NEF XXH3={:016x} {:.3}ms full BLAKE3={} {:.2}ms",
        key.0,
        fast,
        id,
        ms(t)
    );
    assert_eq!(id, alba_model::AssetId::from_bytes(&fs::read(&path)?));
    let jpg = FlashRawDecoder.extract_preview(&path)?.unwrap();
    let img = image::load_from_memory(&jpg.jpeg)?.into_rgb8();
    let disk = DiskPreviewCache::new(dir, DiskPreviewCache::DEFAULT_QUOTA)?;
    let memory = MemoryLruCache::new(512 << 20);
    for size_tier in [SizeTier::Grid, SizeTier::Large] {
        let k = PreviewKey {
            fast_key: key,
            recipe_hash: [1; 32],
            size_tier,
            renderer_version: 1,
        };
        let t = Instant::now();
        for _ in 0..1000 {
            assert!(disk.get(k)?.is_none())
        }
        let absent = ms(t);
        let before = disk.used_bytes();
        let t = Instant::now();
        let preview = disk.get_or_render(k, || Ok(img.clone()))?;
        let cold = ms(t);
        let wh = preview.dimensions();
        memory.insert(k, preview);
        let mut times = vec![];
        for _ in 0..11 {
            let t = Instant::now();
            let hit = disk.get(k)?.unwrap();
            times.push(ms(t));
            assert_eq!(hit.dimensions(), wh);
        }
        let t = Instant::now();
        for _ in 0..10000 {
            black_box(memory.get(&k).unwrap());
        }
        let ns = ms(t) * 100.;
        println!(
            "{size_tier:?} {wh:?} bytes={} disk_miss_us={absent:.3} build_ms={cold:.2} disk_hit_decode_ms={:.3} memory_hit_ns={ns:.1}",
            disk.used_bytes() - before,
            median(times)
        );
    }
    Ok(())
}

fn batch(root: &Path, dir: &Path, icc: Vec<u8>, oracle: &Value) -> Result<()> {
    let snapshot = dir.join("batch.json");
    let specs: Vec<_> = [9, 10, 11, 13, 14, 15, 16, 17, 18, 20]
        .into_iter()
        .map(|n| json!(format!("E{n:03}.NEF")))
        .collect();
    let originals = specs
        .iter()
        .map(|v| {
            let name = v.as_str().unwrap();
            let path = root.join(name);
            assert_eq!(
                hash(&fs::read(&path).unwrap()),
                oracle["files"][name]["sha256"]
            );
            (
                name.to_owned(),
                fs::metadata(path).unwrap().modified().unwrap(),
            )
        })
        .collect::<Vec<_>>();
    let active = AtomicUsize::new(0);
    let peak = AtomicUsize::new(0);
    let started = AtomicUsize::new(0);
    let execute = |i: usize, s: &Value| {
        let t = Instant::now();
        started.fetch_add(1, SeqCst);
        peak.fetch_max(active.fetch_add(1, SeqCst) + 1, SeqCst);
        let name = s.as_str().unwrap();
        let preview = FlashRawDecoder.extract_preview(&root.join(name))?.unwrap();
        let rgb = image::load_from_memory(&preview.jpeg)
            .map_err(|e| AlbaError::Decode(e.to_string()))?
            .into_rgb16();
        let mut exif = Metadata::new();
        exif.set_tag(ExifTag::Artist("Alba".into()));
        let opts = ExportOptions {
            long_edge_px: Some(2048),
            sharpen: 0.25,
            quality: 94,
            exif_metadata: Some(exif),
            icc: Some(icc.clone()),
            ..Default::default()
        };
        let input = RgbInput {
            width: rgb.width(),
            height: rgb.height(),
            samples: Samples::U16(&rgb),
            encoding: Encoding::Display,
        };
        let path = destination(dir, "{stem}-{seq}.{ext}", name, i + 1, opts.format);
        let out = export(&path, input, &opts, &BuiltinEncoder, Collision::Number)?;
        println!(
            "  {name} {}x{} -> {} {:.2}ms",
            rgb.width(),
            rgb.height(),
            out.file_name().unwrap().to_string_lossy(),
            ms(t)
        );
        active.fetch_sub(1, SeqCst);
        Ok(out)
    };
    let new_queue = || {
        BoundedExportQueue::new(
            6,
            3 << 30,
            BoundedExportQueue::RESERVATION_45MP,
            Priority::BelowNormal,
        )
    };
    let q = new_queue()?;
    let t = Instant::now();
    let (tx, rx) = mpsc::channel();
    let first = std::thread::scope(|scope| {
        let worker = scope.spawn(|| {
            q.run(&snapshot, specs, execute, |e| {
                if let ExportProgress::Finished { completed, .. } = e {
                    if completed == 1 {
                        q.pause();
                        tx.send(()).unwrap()
                    }
                    if completed == 3 {
                        q.cancel()
                    }
                }
            })
        });
        rx.recv_timeout(Duration::from_secs(60)).unwrap();
        let at = started.load(SeqCst);
        std::thread::sleep(Duration::from_millis(150));
        assert_eq!(started.load(SeqCst), at);
        println!("pause=150ms starts_before_after={at}/{at} resume");
        q.resume();
        worker.join().unwrap()
    })?;
    for job in &first.jobs {
        assert!(job.error.is_none(), "{:?}", job.error)
    }
    let n = first.completed();
    assert!((3..=4).contains(&n));
    assert_eq!(n, Snapshot::load(&snapshot)?.completed());
    println!(
        "cancel_after=3 checkpoint={n}/10 slots={} elapsed_ms={:.2}",
        q.slots(),
        ms(t)
    );
    drop(q);
    let resumed = new_queue()?.run(&snapshot, vec![], execute, |_| {})?;
    let elapsed = ms(t);
    assert_eq!(resumed.completed(), 10);
    assert_eq!(started.load(SeqCst), 10);
    assert_eq!(peak.load(SeqCst), 2);
    let mut bytes = 0;
    for job in resumed.jobs {
        let jpeg = fs::read(job.output.unwrap())?;
        bytes += jpeg.len();
        let mut dec = image::codecs::jpeg::JpegDecoder::new(Cursor::new(&jpeg))?;
        assert_eq!(dec.icc_profile()?.as_ref(), Some(&icc));
        let tags = exif::Reader::new().read_from_container(&mut Cursor::new(&jpeg))?;
        assert_eq!(
            tags.get_field(exif::Tag::Artist, exif::In::PRIMARY)
                .unwrap()
                .display_value()
                .to_string(),
            "\"Alba\""
        );
        let img: RgbImage = image::load_from_memory(&jpeg)?.into_rgb8();
        assert_eq!(img.dimensions(), (2048, 1365));
    }
    println!(
        "new_queue resume={} completed=10/10 started=10 peak_slots=2 total_ms={elapsed:.2} bytes={bytes} JPEG+ICC+EXIF readback=10/10",
        10 - n
    );
    for (name, modified) in originals {
        let path = root.join(&name);
        assert_eq!(modified, fs::metadata(&path)?.modified()?);
        assert_eq!(hash(&fs::read(&path)?), oracle["files"][&name]["sha256"]);
    }
    println!("10/10 export sources SHA256 before/after + mtime OK");
    Ok(())
}
fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).map(PathBuf::from).collect();
    let dir = tempfile::tempdir_in(".")?;
    if args.len() == 3 || args[3] == Path::new("raw") {
        raw(&args[0], &args[1])?
    }
    if args.len() == 3 || args[3] == Path::new("io") {
        cache(&args[0], dir.path())?;
        batch(
            &args[0],
            dir.path(),
            fs::read(&args[2])?,
            &read(args[1].join("oracle.json"))?,
        )?;
    }
    dir.close()?;
    println!("temporary directory removed");
    Ok(())
}
