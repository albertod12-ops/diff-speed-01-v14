#!/bin/bash
# Build the v14 native addon (solve.cc -> entry/solve.node).
#
# Fixed x86-64 baseline: no -march=native, the grader CPU is not this
# CPU. N-API 8 only, so the addon loads on the grader's Node 22.23.4.
# libstdc++/libgcc are linked statically, so the addon carries its own
# C++ runtime (the grader image is Debian bookworm, older than this
# Ubuntu 24.04 build host). Exceptions and RTTI are off: nothing may
# throw across the N-API boundary.
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
DEST="${1:-$HERE/../entry/solve.node}"
g++ -O3 -std=c++17 -fPIC -shared -static-libstdc++ -static-libgcc \
  -fno-exceptions -fno-rtti \
  -DNAPI_VERSION=8 -I/usr/include/node \
  -o "$DEST" "$HERE/solve.cc"
strip "$DEST"
ls -la "$DEST"
