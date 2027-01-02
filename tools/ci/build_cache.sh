#!/usr/bin/env bash
# Keeps the build scripts' outputs between CI runs, for ci.yml's actions/cache:
# the kernels' SPIR-V (crates/vkcore/build.rs: <kernel>.spv beside the
# <kernel>.hash stamp of its source, includes, defines, flags and slangc) and
# the C++ objects (crates/pyvk/build.rs: objects/<file>-<hash>.o, named by a
# hash of the source, the headers, the compiler and its flags). The build
# scripts reuse exactly those whose inputs are unchanged and rebuild the rest,
# so a cache restored from an older commit is as good as a fresh build. (What
# the hashes leave out, the slangc release, the compiler's version and the
# PyTorch release, is in the cache key.)
#
#   tools/ci/build_cache.sh restore DIR   before cargo: DIR into the build
#                                         scripts' OUT_DIRs under target/
#   tools/ci/build_cache.sh save DIR      after: DIR becomes this build's outputs
#
# The OUT_DIRs are found by the files the scripts write (kernels.rs,
# opcodes.h): where Cargo puts them changed in Rust 1.100. One restored by
# rust-cache gets DIR; where there is none (a cold target/), cargo builds
# everything and `save` keeps it for the next run.
set -euo pipefail
cmd=$1 dir=$2

vkcore_outs() { find target -path '*vkcore*' -name kernels.rs -printf '%h\n' 2>/dev/null | sort -u; }
pyvk_outs() { find target -path '*pyvk*' -name opcodes.h -printf '%h\n' 2>/dev/null | sort -u; }

case $cmd in
restore)
  mkdir -p "$dir/spirv" "$dir/objects"
  echo "cache: $(ls "$dir/spirv" | grep -c '\.spv$' || true) kernels, $(ls "$dir/objects" | wc -l) objects"
  for out in $(vkcore_outs); do cp -p "$dir"/spirv/* "$out"/ 2>/dev/null || true; echo "restored into $out"; done
  for out in $(pyvk_outs); do mkdir -p "$out/objects"; cp -p "$dir"/objects/* "$out/objects"/ 2>/dev/null || true; echo "restored into $out"; done
  # (newer than this: the OUT_DIRs this run's build writes)
  touch "$dir/.restored"
  ;;
save)
  new=$(mktemp -d)
  mkdir -p "$new/spirv" "$new/objects"
  # From the OUT_DIRs this run's build wrote (all of them if cargo reran no
  # build script), and of those only the kernels in the table: nothing of
  # deleted kernels or other builds' target/ layouts.
  fresh() { for out in $($1); do [ "$out/$2" -nt "$dir/.restored" ] && echo "$out"; done; true; }
  vk=$(fresh vkcore_outs kernels.rs); [ -n "$vk" ] || vk=$(vkcore_outs)
  py=$(fresh pyvk_outs opcodes.h); [ -n "$py" ] || py=$(pyvk_outs)
  for out in $vk; do
    grep -o 'include_bytes!("[^"]*\.spv")' "$out/kernels.rs" | sed 's/^include_bytes!("//; s/")$//' |
      while read -r spv; do cp -p "$spv" "${spv%.spv}.hash" "$new/spirv/"; done
  done
  for out in $py; do
    cp -p "$out"/objects/* "$new/objects/"
  done
  rm -rf "$dir" && mv "$new" "$dir"
  echo "saved $(ls "$dir/spirv" | grep -c '\.spv$' || true) kernels, $(ls "$dir/objects" | wc -l) objects"
  ;;
*)
  echo "usage: $0 restore|save DIR" >&2; exit 2 ;;
esac
