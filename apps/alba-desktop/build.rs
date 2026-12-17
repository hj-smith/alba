fn main() {
    println!("cargo:rerun-if-changed=../ui/shaders/alba_develop.wgsl");
    tauri_build::build()
}
