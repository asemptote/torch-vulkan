#!/usr/bin/env bash
# Cross-compiles torch-vulkan's Python module for Termux on 32-bit ARM
# Android (armv7-linux-androideabi, API 24+), on a desktop: the counterpart
# of tools/build-termux.sh, for devices too small to build on (a Fire TV's
# 1.5 GB of RAM builds it in an hour, with 900 MB of Rust and build output
# on its 4 GB of storage). From the repo root:
#   tools/build-android-cross.sh [OUT_DIR]
# OUT_DIR (default target/android-armv7) gets torch_vulkan/, a copy of
# python/torch_vulkan with _native.abi3.so and _build_info.py, and
# torch_vulkan.tar of it: on the device, extract it and run with
# PYTHONPATH=<that directory> (see tools/build-termux.sh on reaching the GPU).
#
# Needs:
# - `rustup target add armv7-linux-androideabi`.
# - slangc, as for any build, or VKCORE_PREBUILT_SPIRV.
# - An Android NDK (NDK=..., default ~/tools/android-ndk-r30) whose clang
#   agrees with the one that built Termux's torch: the one Termux builds its
#   packages with (TERMUX_NDK_VERSION_NUM in termux-packages'
#   scripts/properties.sh). r29's clang (r563880c) passes a struct whose
#   8-byte alignment comes from a base class, such as std::optional<int64_t>,
#   at a 4-byte boundary in registers. Torch then calls the module's kernels
#   with their arguments shifted (linalg.eigvals crashed in argmin).
# - A sysroot pulled from the device's Termux (SYSROOT=..., default
#   ~/tools/termux-armv7-sysroot), in Termux's usr/ layout:
#     usr/include/python3.14, usr/lib/libpython3.14.so, usr/lib/libc++_shared.so,
#     usr/lib/python3.14/site-packages/torch/{include,version.py,
#       lib/libc10.so,lib/libtorch.so,lib/libtorch_cpu.so}
#   for example with `tar ch` of those paths under $PREFIX/.. on the device.
#   (libc++: the objects use the NDK's libc++ headers, std::__ndk1 as Termux's
#   torch does, and link Termux's libc++_shared.so, the one the device loads.)
set -eo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
OUT=${1:-$ROOT/target/android-armv7}
NDK=${NDK:-$HOME/tools/android-ndk-r30}
SYSROOT=${SYSROOT:-$HOME/tools/termux-armv7-sysroot}
API=${API:-24}
TARGET=armv7-linux-androideabi
PY=3.14
TERMUX_PREFIX=/data/data/com.termux/files/usr

# Paths the tools (cargo, rustc and the NDK's, native programs on Windows) can
# read, and the NDK's prebuilt directory and wrapper suffix for this host.
case "$(uname -s)" in
  MINGW* | MSYS* | CYGWIN*) w() { cygpath -m "$1"; }; HOST=windows-x86_64; EXE=.exe; WRAP=.cmd ;;
  Darwin) w() { printf '%s' "$1"; }; HOST=darwin-x86_64; EXE=; WRAP= ;;
  *) w() { printf '%s' "$1"; }; HOST=linux-x86_64; EXE=; WRAP= ;;
esac
BIN=$NDK/toolchains/llvm/prebuilt/$HOST/bin
[ -x "$BIN/clang$EXE" ] || { echo "no NDK at $NDK (NDK=...)" >&2; exit 1; }
LIB=$SYSROOT/usr/lib
TORCH=$LIB/python$PY/site-packages/torch
[ -f "$TORCH/version.py" ] || { echo "no Termux sysroot at $SYSROOT (SYSROOT=...)" >&2; exit 1; }
TORCH_VERSION=$(sed -n "s/^__version__ = '\([^'+]*\).*/\1/p" "$TORCH/version.py")

export TORCH_DIR=$(w "$TORCH")
# The NDK's wrappers pass --target=armv7a-linux-androideabi$API, so the cc
# crate adds no --target of its own.
export CC_armv7_linux_androideabi=$(w "$BIN/armv7a-linux-androideabi$API-clang$WRAP")
export CXX_armv7_linux_androideabi=$(w "$BIN/armv7a-linux-androideabi$API-clang++$WRAP")
# Termux's clang defines __TERMUX__ and the NDK's does not. Torch's
# headers depend on it: torch/headeronly/macros/Macros.h makes `__ANDROID__ &&
# !__TERMUX__` C10_ANDROID and C10_MOBILE. Those turn inline accessors into
# calls that Termux's libc10 does not export (dlopen: cannot locate symbol
# c10::impl::tls_local_dispatch_key_set()).
export CFLAGS_armv7_linux_androideabi="-D__TERMUX__"
export CXXFLAGS_armv7_linux_androideabi="-D__TERMUX__"
export AR_armv7_linux_androideabi=$(w "$BIN/llvm-ar$EXE")
# The linker is clang itself, with the target as an argument (on Windows a .cmd
# wrapper would meet cmd.exe's 8 KB command-line limit). crates/pyvk/build.rs
# adds its rpaths for a Linux host only, so they are here: beside an installed
# wheel, Termux's torch, and Termux's libraries, as a build in Termux has them.
export CARGO_TARGET_ARMV7_LINUX_ANDROIDEABI_LINKER=$(w "$BIN/clang$EXE")
export CARGO_TARGET_ARMV7_LINUX_ANDROIDEABI_RUSTFLAGS="-C link-arg=--target=armv7a-linux-androideabi$API \
-C link-arg=-Wl,-rpath,\$ORIGIN/../torch/lib -C link-arg=-Wl,-rpath,$TERMUX_PREFIX/lib/python$PY/site-packages/torch/lib \
-C link-arg=-Wl,-rpath,$TERMUX_PREFIX/lib"
# pyo3 (abi3) must link libpython on Android, and there is no Python for the
# target here to ask for its configuration.
export PYO3_CROSS=1
export PYO3_CROSS_LIB_DIR=$(w "$LIB")
export PYO3_CROSS_PYTHON_VERSION=$PY
export PYO3_CROSS_PYTHON_IMPLEMENTATION=CPython
export PYO3_NO_PYTHON=1
unset PYO3_PYTHON

cargo build --release -p pyvk --target $TARGET -j "${JOBS:-8}"
SO=${CARGO_TARGET_DIR:-$ROOT/target}/$TARGET/release/lib_native.so

rm -rf "$OUT/torch_vulkan"
mkdir -p "$OUT"
cp -r python/torch_vulkan "$OUT/torch_vulkan"
find "$OUT/torch_vulkan" -name __pycache__ -prune -exec rm -rf {} +
rm -f "$OUT/torch_vulkan"/_native* "$OUT/torch_vulkan/_build_info.py"
"$BIN/llvm-strip$EXE" --strip-debug -o "$OUT/torch_vulkan/_native.abi3.so" "$SO"
cat > "$OUT/torch_vulkan/_build_info.py" <<EOF
# Written by tools/build-android-cross.sh: the PyTorch this build was compiled
# against (checked when torch_vulkan is imported).
TORCH_VERSION = "$TORCH_VERSION"
EOF
(cd "$OUT" && tar -cf torch_vulkan.tar torch_vulkan)  # (relative: GNU tar reads C:/... as a remote host)
echo "built $OUT/torch_vulkan against torch $TORCH_VERSION"
