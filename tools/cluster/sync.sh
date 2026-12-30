#!/bin/bash
# Copies this working tree (the files git tracks or would track, so
# uncommitted changes too, and the site's tools/cluster/cluster.env) to
# ~/torch-vulkan on HOST (or $TORCH_VULKAN_DIR: a directory name under ~, or
# an absolute path such as $CLUSTER_TREES/NAME, so that two working trees can
# share a host), and optionally builds there:
#   [TORCH_VULKAN_DIR=torch-vulkan-perf] tools/cluster/sync.sh HOST [--build] [ssh options, e.g. -J GATEWAY]
# Without ssh options, cluster.env's CLUSTER_SSH (and CLUSTER_USER). Run
# from the repo root.
#
# The copy matches the working tree: a file the previous sync copied that
# this one does not (deleted, renamed, or another branch's) is removed. The
# list of what was copied is kept in the copy, in .sync-files. Nothing else
# is removed: not .venv, build.log, the built extension
# (python/torch_vulkan/_native*), __pycache__, Cargo's target directories,
# results or scratch files, nor anything there before the first sync that
# kept .sync-files. (Directories left empty stay.)
#
# --build rebuilds with build.sh, which removes the old extension first, and
# exits with the build's status: a failed build fails this script, and
# leaves no extension for tests to import.
set -euo pipefail
HOST=$1; shift
DIR=${TORCH_VULKAN_DIR:-torch-vulkan}
case "$DIR" in
  /*) TREE=$DIR ;;
  */*|.*|"") echo "TORCH_VULKAN_DIR: a directory name under ~, or an absolute path" >&2; exit 2 ;;
  *) TREE="\$HOME/$DIR" ;;  # (expanded on HOST)
esac
BUILD=0
if [ "${1:-}" = "--build" ]; then BUILD=1; shift; fi
if [ $# = 0 ]; then
  if [ -f tools/cluster/cluster.env ]; then . tools/cluster/cluster.env; fi
  set -- ${CLUSTER_SSH:-}
  case "$HOST" in *@*) ;; *) HOST=${CLUSTER_USER:+$CLUSTER_USER@}$HOST ;; esac
fi
archive=$(mktemp -t torch-vulkan-src.XXXXXX)
trap 'rm -f "$archive"' EXIT
{ git ls-files -co --exclude-standard; ls tools/cluster/cluster.env 2>/dev/null || true; } |
  tar czf "$archive" --force-local -T -
# On HOST: the archive's file list as the new .sync-files; the files of the
# old list that are not in the new one removed (removed before the unpacking,
# which restores anything removed by mistake); then the archive unpacked
# (-m: the files dated now, not with their local times, which can be older
# than the host's last build: cargo would then see nothing to rebuild).
ssh "$@" "$HOST" "set -e; export LC_ALL=C; mkdir -p $TREE && cd $TREE && cat > .sync-archive && tar tzf .sync-archive > .sync-files.new &&
  if [ -f .sync-files ]; then sort -u .sync-files.new > .sync-new.sorted; sort -u .sync-files |
    comm -23 - .sync-new.sorted | while IFS= read -r f; do rm -f -- \"\$f\"; done; rm -f .sync-new.sorted; fi &&
  tar xzmf .sync-archive && mv .sync-files.new .sync-files && rm -f .sync-archive" < "$archive"
if [ $BUILD = 1 ]; then
  ssh "$@" "$HOST" "TORCH_VULKAN=$TREE bash $TREE/tools/cluster/build.sh; code=\$?; tail -1 \${LOG:-$TREE/build.log}; exit \$code"
fi
