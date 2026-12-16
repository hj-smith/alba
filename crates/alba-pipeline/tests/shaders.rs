#[test]
fn naga_strict() {
    for entry in std::fs::read_dir("src/wgsl").unwrap() {
        let path = entry.unwrap().path();
        if path.extension().unwrap() != "wgsl" {
            continue;
        }
        let s = std::fs::read_to_string(path).unwrap();
        let m =
            naga::front::wgsl::parse_str(&s).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&s)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&m)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&s)));
    }
}
#[test]
fn compile_pipeline() {
    let gpu = alba_pipeline::gpu_exec::Gpu::new().unwrap();
    let _raw = alba_pipeline::raw_gpu::RawGpu::new(&gpu).unwrap();
    println!(
        "{} {:?} {:?}",
        gpu.info.name, gpu.info.backend, gpu.info.device_type
    );
    #[cfg(windows)]
    assert_eq!(gpu.info.backend, wgpu::Backend::Dx12);
}
