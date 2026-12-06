# Development only: do not rebuild the host or package Python edits.
{ pkgs ? import <nixpkgs> {} }:
pkgs.mkShellNoCC {
  packages = [ (pkgs.python3.withPackages (ps: [ ps.jinja2 ])) pkgs.tmux pkgs.llvmPackages_21.clang-unwrapped pkgs.llvmPackages_21.lld ];
  LLVM_PATH = "${pkgs.llvmPackages_21.libllvm.lib}/lib/libLLVM.so";
  LIBC_PATH = "${pkgs.glibc}/lib/libc.so.6";
  M_PATH = "${pkgs.glibc}/lib/libm.so.6";
  ROCM_PATH = "${pkgs.rocmPackages.rocm-comgr}";
  DEV = "KFD+AMD";
}
