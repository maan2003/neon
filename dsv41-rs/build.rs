use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn host_arch_tag() -> &'static str {
    match env::consts::ARCH {
        "x86_64" => "x86_64",
        "aarch64" => "aarch64",
        other => other,
    }
}

fn is_native_cc(cc: &str) -> bool {
    let arch = host_arch_tag();
    match Command::new(cc).arg("-dumpmachine").output() {
        Ok(out) if out.status.success() => {
            let s = String::from_utf8_lossy(&out.stdout);
            s.trim().contains(arch)
        }
        _ => false,
    }
}

fn which_in_path(name: &str) -> Option<String> {
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let cand = dir.join(name);
        if cand.is_file() {
            return Some(cand.to_string_lossy().into_owned());
        }
    }
    None
}

fn find_nix_wrapper_cc() -> Option<String> {
    let store = Path::new("/nix/store");
    let entries = fs::read_dir(store).ok()?;
    let mut gcc_cands: Vec<PathBuf> = Vec::new();
    let mut clang_cands: Vec<PathBuf> = Vec::new();
    for ent in entries.flatten() {
        let fname = ent.file_name();
        let s = fname.to_string_lossy();
        if s.contains("-gcc-wrapper-") {
            let p = ent.path().join("bin/gcc");
            if p.is_file() {
                gcc_cands.push(p);
            }
        } else if s.contains("-clang-wrapper-") {
            let p = ent.path().join("bin/clang");
            if p.is_file() {
                clang_cands.push(p);
            }
        }
    }
    gcc_cands.sort();
    clang_cands.sort();
    for p in gcc_cands.into_iter().rev().chain(clang_cands.into_iter().rev()) {
        let s = p.to_string_lossy().into_owned();
        if is_native_cc(&s) {
            return Some(s);
        }
    }
    None
}

fn find_compiler() -> String {
    if let Ok(env_cc) = env::var("CC") {
        if !env_cc.trim().is_empty() {
            return env_cc;
        }
    }
    for cand in ["gcc", "cc", "clang"] {
        if let Some(p) = which_in_path(cand) {
            let is_unwrapped_nix = p.starts_with("/nix/store/") && !p.contains("-wrapper-");
            if !is_unwrapped_nix && is_native_cc(&p) {
                return p;
            }
        }
    }
    if let Some(p) = find_nix_wrapper_cc() {
        return p;
    }
    for cand in ["gcc", "clang", "cc"] {
        if let Some(p) = which_in_path(cand) {
            return p;
        }
    }
    panic!("Could not locate a native C compiler (gcc/clang/cc) to compile dsv41_nvme.c; set CC=/path/to/gcc");
}

fn find_ar() -> String {
    if let Ok(ar) = env::var("AR") {
        if !ar.trim().is_empty() {
            return ar;
        }
    }
    for cand in ["ar", "llvm-ar"] {
        if let Some(p) = which_in_path(cand) {
            return p;
        }
    }
    "ar".to_string()
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let csrc = manifest_dir.join("csrc/dsv41_nvme.c");

    println!("cargo:rerun-if-changed={}", csrc.display());
    println!("cargo:rerun-if-env-changed=CC");
    println!("cargo:rerun-if-env-changed=AR");

    if !csrc.is_file() {
        panic!("Missing C NVMe source: {}", csrc.display());
    }

    let cc = find_compiler();
    let ar = find_ar();
    let obj_path = out_dir.join("dsv41_nvme.o");
    let lib_path = out_dir.join("libdsv41_nvme.a");

    let status = Command::new(&cc)
        .args([
            "-O3",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-fPIC",
            "-pthread",
            "-c",
        ])
        .arg(&csrc)
        .arg("-o")
        .arg(&obj_path)
        .status()
        .unwrap_or_else(|e| panic!("Failed to invoke C compiler '{}': {}", cc, e));

    if !status.success() {
        panic!(
            "Failed to compile {} with {} (status={:?})",
            csrc.display(),
            cc,
            status
        );
    }

    let _ = fs::remove_file(&lib_path);
    let ar_status = Command::new(&ar)
        .args(["rcs"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .unwrap_or_else(|e| panic!("Failed to invoke archiver '{}': {}", ar, e));

    if !ar_status.success() {
        panic!(
            "Failed to create static library {} with {}",
            lib_path.display(),
            ar
        );
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=dsv41_nvme");
    println!("cargo:rustc-link-lib=pthread");
}
