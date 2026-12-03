//! Compile the P0 registration protocol (`proto/registration.proto`) with prost,
//! using the vendored protoc so no system protoc is required.

fn main() {
    let protoc = protoc_bin_vendored::protoc_bin_path().expect("vendored protoc");
    std::env::set_var("PROTOC", protoc);
    prost_build::compile_protos(&["proto/registration.proto"], &["proto"])
        .expect("compile registration.proto");
    println!("cargo:rerun-if-changed=proto/registration.proto");
}
