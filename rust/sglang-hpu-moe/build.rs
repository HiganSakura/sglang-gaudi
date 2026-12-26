//! Bindings to Habana's Synapse C API, generated from the installed headers. The crate builds only on a Gaudi host.

fn main() {
    let include = "/usr/include/habanalabs";
    println!("cargo:rustc-link-search=native=/usr/lib/habanalabs");
    println!("cargo:rustc-link-lib=dylib=Synapse");
    println!("cargo:rerun-if-changed={include}/synapse_api.h");
    let bindings = bindgen::Builder::default()
        .header(format!("{include}/synapse_api.h"))
        .clang_arg(format!("-I{include}"))
        .allowlist_function("syn.*")
        .allowlist_type("syn.*|_syn.*")
        .allowlist_var("syn.*|SYN_.*|HABANA_.*")
        // Plain constants: a C enum value Rust does not know must not become undefined behaviour.
        .default_enum_style(bindgen::EnumVariation::Consts)
        .prepend_enum_name(false)
        .derive_default(true)
        // The header's comments are prose, not Rust; as doc comments they become failing doctests.
        .generate_comments(false)
        .layout_tests(false)
        .generate()
        .expect("generate the Synapse bindings");
    let out = std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap());
    bindings.write_to_file(out.join("synapse.rs")).expect("write the Synapse bindings");

    // The kernels' node parameters (`ns_<Kernel>::Params...`), a C++ header: the layouts a graph built ahead of
    // time passes to synNodeCreate, exactly as the bridge lays them out.
    println!("cargo:rerun-if-changed={include}/perf_lib_layer_params.h");
    let params = bindgen::Builder::default()
        .header(format!("{include}/perf_lib_layer_params.h"))
        .clang_args(["-x", "c++", "-std=c++17", &format!("-I{include}")])
        .enable_cxx_namespaces()
        .allowlist_type("ns_.*")
        .default_enum_style(bindgen::EnumVariation::Consts)
        .derive_default(true)
        .generate_comments(false)
        .layout_tests(false)
        .generate()
        .expect("generate the kernel parameter bindings");
    params.write_to_file(out.join("kernel_params.rs")).expect("write the kernel parameter bindings");

    // The bridge's ordering hooks behind a C entry point that cannot throw into Rust.
    println!("cargo:rerun-if-changed=src/aot/bridge_order.cpp");
    cc::Build::new().cpp(true).file("src/aot/bridge_order.cpp").flag("-std=c++17").compile("aot_bridge_order");
    println!("cargo:rustc-link-lib=dylib=dl");
}
