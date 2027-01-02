# Termux package recipe

`python-torch-vulkan/build.sh` is a recipe for Termux's package builder, in
the layout of the Termux User Repository (TUR: `tur/<package>/build.sh`)
and termux-packages. It is kept here for submission; nothing is published
from this repository.

The release wheels for Termux are pinned to one `python-torch` version
(M40), so after Termux upgrades PyTorch, importing torch_vulkan fails until
a new release. A package that Termux rebuilds against its own
`python-torch` avoids that gap.

What the recipe does:

- Downloads the release's source tarball and its SPIR-V tarball
  (`torch-vulkan-spirv-vX.Y.Z.tar.gz`). The kernels are not compiled here:
  there is no slangc for Android, and SPIR-V is portable.
- Cross-compiles the Rust and C++ layers (`cargo build -p pyvk`) against
  `python-torch`'s headers and libraries in the build prefix, with the
  same settings as `tools/build-android-cross.sh` (`__TERMUX__`, pyo3's
  cross-compilation variables, an rpath to Termux's lib).
- Records the torch version in `_build_info.py`, packs the wheel with
  `tools/termux_wheel.py --platform android_<API>_<arch>`, and unpacks it
  into site-packages.

Keeping it current:

- After a release is published, `packaging/termux/update.sh X.Y.Z` sets
  the version and both checksums (the checksums here are placeholders
  until the first release with the recipe).
- When `python-torch` changes version, the package must be rebuilt: bump
  `TERMUX_PKG_REVISION`. A build against a different torch refuses to
  import, with an error naming both versions.

Reaching the GPU needs Android's Vulkan loader
(`pkg install vulkan-loader-android`), as for the wheels; see
`tools/build-termux.sh`.
