TERMUX_PKG_HOMEPAGE=https://github.com/asemptote/torch-vulkan
TERMUX_PKG_DESCRIPTION="Vulkan backend for PyTorch: torch tensors on the device's GPU"
TERMUX_PKG_LICENSE="Apache-2.0, MIT"
TERMUX_PKG_LICENSE_FILE="LICENSE, LICENSE-APACHE, LICENSE-MIT, NOTICE"
TERMUX_PKG_MAINTAINER="@asemptote"
TERMUX_PKG_VERSION="0.3.0"
# The kernels, compiled to SPIR-V by the release workflow: there is no slangc
# for Android, and SPIR-V is portable. packaging/termux/update.sh VERSION
# fills in the version and both checksums from a published release.
TERMUX_PKG_SRCURL=(
	"https://github.com/asemptote/torch-vulkan/archive/refs/tags/v${TERMUX_PKG_VERSION}.tar.gz"
	"https://github.com/asemptote/torch-vulkan/releases/download/v${TERMUX_PKG_VERSION}/torch-vulkan-spirv-v${TERMUX_PKG_VERSION}.tar.gz"
)
TERMUX_PKG_SHA256=(
	0000000000000000000000000000000000000000000000000000000000000000
	0000000000000000000000000000000000000000000000000000000000000000
)
# Compiled against python-torch's headers and libraries: rebuild (bump
# TERMUX_PKG_REVISION) whenever python-torch changes version. A build
# against another torch refuses to import (_build_info.py).
TERMUX_PKG_DEPENDS="libc++, python, python-torch, vulkan-loader"
TERMUX_PKG_BUILD_DEPENDS="python-torch"
TERMUX_PKG_PLATFORM_INDEPENDENT=false
TERMUX_PKG_BUILD_IN_SRC=true
TERMUX_PKG_AUTO_UPDATE=false

termux_step_get_source() {
	# The source tarball into the source directory, the SPIR-V tarball
	# (flat .spv files) into spirv/ inside it.
	local src="${TERMUX_PKG_SRCURL[0]}" spirv="${TERMUX_PKG_SRCURL[1]}"
	local src_file="$TERMUX_PKG_CACHEDIR/$(basename "$src")"
	local spirv_file="$TERMUX_PKG_CACHEDIR/$(basename "$spirv")"
	termux_download "$src" "$src_file" "${TERMUX_PKG_SHA256[0]}"
	termux_download "$spirv" "$spirv_file" "${TERMUX_PKG_SHA256[1]}"
	mkdir -p "$TERMUX_PKG_SRCDIR"
	tar -xzf "$src_file" -C "$TERMUX_PKG_SRCDIR" --strip-components=1
	mkdir -p "$TERMUX_PKG_SRCDIR/spirv"
	tar -xzf "$spirv_file" -C "$TERMUX_PKG_SRCDIR/spirv"
}

termux_step_pre_configure() {
	termux_setup_rust

	local site="$TERMUX_PREFIX/lib/python${TERMUX_PYTHON_VERSION}/site-packages"
	export VKCORE_PREBUILT_SPIRV="$TERMUX_PKG_SRCDIR/spirv"
	export TORCH_DIR="$site/torch"
	# Torch's headers make `__ANDROID__ && !__TERMUX__` a mobile build whose
	# inline accessors call functions Termux's libc10 does not export. Termux's
	# own clang defines __TERMUX__; define it in case this toolchain does not.
	export CXXFLAGS="$CXXFLAGS -D__TERMUX__"
	export CFLAGS="$CFLAGS -D__TERMUX__"
	# pyo3 (abi3) links libpython on Android, with no target Python to ask.
	export PYO3_CROSS=1
	export PYO3_CROSS_LIB_DIR="$TERMUX_PREFIX/lib"
	export PYO3_CROSS_PYTHON_VERSION="$TERMUX_PYTHON_VERSION"
	export PYO3_CROSS_PYTHON_IMPLEMENTATION=CPython
	export PYO3_NO_PYTHON=1
	unset PYO3_PYTHON
	# libpython and libc++_shared from Termux's lib (torch's lib is added by
	# crates/pyvk/build.rs).
	export RUSTFLAGS="${RUSTFLAGS:-} -C link-arg=-Wl,-rpath,$TERMUX_PREFIX/lib"
}

termux_step_make() {
	cargo build --release -p pyvk --target "$CARGO_TARGET_NAME" -j "$TERMUX_PKG_MAKE_PROCESSES"
	cp "${CARGO_TARGET_DIR:-target}/$CARGO_TARGET_NAME/release/lib_native.so" python/torch_vulkan/_native.abi3.so

	local torch_version
	torch_version=$(sed -n "s/^__version__ = '\([^'+]*\).*/\1/p" "$TORCH_DIR/version.py")
	cat > python/torch_vulkan/_build_info.py <<-EOF
	# Written by the Termux package recipe: the PyTorch this build was
	# compiled against (checked when torch_vulkan is imported).
	TORCH_VERSION = "$torch_version"
	EOF

	local arch
	case "$TERMUX_ARCH" in
		aarch64) arch=arm64_v8a ;;
		arm) arch=armeabi_v7a ;;
		x86_64) arch=x86_64 ;;
		i686) arch=x86 ;;
		*) termux_error_exit "unknown architecture $TERMUX_ARCH" ;;
	esac
	python3 tools/termux_wheel.py dist --platform "android-${TERMUX_PKG_API_LEVEL}-${arch}"
}

termux_step_make_install() {
	local wheel
	wheel=$(echo dist/torch_vulkan-*.whl)
	# The wheel's files go straight into site-packages (Root-Is-Purelib: false,
	# one top-level package and its .dist-info): the build machine's pip would
	# refuse an Android wheel.
	local site="$TERMUX_PREFIX/lib/python${TERMUX_PYTHON_VERSION}/site-packages"
	mkdir -p "$site"
	python3 -m zipfile -e "$wheel" "$site"
	echo termux > "$site/$(basename "$wheel" | cut -d- -f1-2).dist-info/INSTALLER"
}
