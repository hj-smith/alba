fn main() {
    println!("cargo:rerun-if-changed=../shaders/alba_develop.wgsl");
    tauri_build::build()
}
