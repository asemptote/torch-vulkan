#!/bin/bash
# Copies this working tree (the files git tracks or would track, so
# uncommitted changes too, and the site's tools/cluster/cluster.env) to
# ~/torch-vulkan on HOST (or $TORCH_VULKAN_DIR: a directory name under ~, or
# an absolute path such as $CLUSTER_TREES/NAME, so that two working trees can
# share a host), and optionally builds there:
#   [TORCH_VULKAN_DIR=torch-vulkan-perf] tools/cluster/sync.sh HOST [--build] [ssh options, e.g. -J GATEWAY]
# Without ssh options, cluster.env's CLUSTER_SSH (and CLUSTER_USER). Run
# from the repo root.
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
# (-m: the files dated now, not with their local times, which can be older
# than the host's last build: cargo would then see nothing to rebuild)
ssh "$@" "$HOST" "mkdir -p $TREE && tar xzmf - -C $TREE" < "$archive"
if [ $BUILD = 1 ]; then
  ssh "$@" "$HOST" "TORCH_VULKAN=$TREE bash $TREE/tools/cluster/build.sh; tail -1 \${LOG:-$TREE/build.log}"
fi
