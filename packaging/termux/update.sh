#!/usr/bin/env bash
# Sets the Termux recipe (python-torch-vulkan/build.sh) to a published
# release: its version and the checksums of the release's source tarball and
# SPIR-V tarball. From the repo root, after the release is published:
#   packaging/termux/update.sh 0.3.0
set -eo pipefail
cd "$(dirname "$0")"
V=${1:?usage: packaging/termux/update.sh VERSION}
V=${V#v}
R=https://github.com/asemptote/torch-vulkan
sum() { curl -fsSL "$1" | sha256sum | cut -d' ' -f1; }
src=$(sum "$R/archive/refs/tags/v$V.tar.gz")
spirv=$(sum "$R/releases/download/v$V/torch-vulkan-spirv-v$V.tar.gz")
# The two checksum lines follow TERMUX_PKG_SHA256=( in the source, SPIR-V order.
awk -v v="$V" -v a="$src" -v b="$spirv" '
	/^TERMUX_PKG_VERSION=/ { print "TERMUX_PKG_VERSION=\"" v "\""; next }
	/^TERMUX_PKG_REVISION=/ { next }
	/^TERMUX_PKG_SHA256=\(/ { print; n = 1; next }
	n == 1 { print "\t" a; n = 2; next }
	n == 2 { print "\t" b; n = 0; next }
	{ print }
' python-torch-vulkan/build.sh > python-torch-vulkan/build.sh.new
mv python-torch-vulkan/build.sh.new python-torch-vulkan/build.sh
echo "python-torch-vulkan $V: source $src, SPIR-V $spirv"
