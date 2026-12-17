#[test]
fn naga_strict() {
    for s in [
        include_str!("../src/wgsl/finish.wgsl"),
        include_str!("../src/wgsl/raw.wgsl"),
        include_str!("../../../apps/ui/shaders/alba_develop.wgsl"),
    ] {
        use naga::back::hlsl;
        let m =
            naga::front::wgsl::parse_str(s).unwrap_or_else(|e| panic!("{}", e.emit_to_string(s)));
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&m)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(s)));
        let options = hlsl::Options {
            shader_model: hlsl::ShaderModel::V5_1,
            ..Default::default()
        };
        let mut output = String::new();
        hlsl::Writer::new(&mut output, &options, &Default::default())
            .write(&m, &info, None)
            .unwrap();
        assert!(!output.is_empty());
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
