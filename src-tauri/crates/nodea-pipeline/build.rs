fn main() {
    // A vendored protoc, as in nodea-proto.
    std::env::set_var("PROTOC", protoc_bin_vendored::protoc_bin_path().unwrap());

    let proto_dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../protos");
    let proto = format!("{proto_dir}/pipeline.proto");
    println!("cargo:rerun-if-changed={proto}");

    tonic_build::configure()
        // The rpc is named `Connect`, which collides with the generated
        // client's `connect` constructor; the node calls it by hand instead.
        .build_client(false)
        .compile(&[proto.as_str()], &[proto_dir])
        .unwrap_or_else(|e| panic!("protobuf compile error: {e}"));
}
