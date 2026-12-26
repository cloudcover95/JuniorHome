// SPDX-License-Identifier: MIT
// Links the compiled C11/NEON shared library libjunior_trit_mcp from ../bin/
use std::env;
use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let bin_dir = manifest_dir.parent().unwrap().join("bin");
    println!("cargo:rustc-link-search=native={}", bin_dir.display());
    println!("cargo:rustc-link-lib=dylib=junior_trit_mcp");
    println!("cargo:rerun-if-changed=../include/junior_trit.h");
    println!("cargo:rerun-if-changed=../src/trit_kernel.c");
}
