#!/usr/bin/env bash
# Fetch the seven third-party C++ dependencies RoboGrammar builds against.
#
# They are ordinary git submodules of upstream RoboGrammar and are NOT shipped in
# this package (they add ~240 MB of unmodified third-party source). This script
# clones each one at the EXACT commit the paper's container was built from, so the
# build is reproducible.
#
#   bash RoboGrammar/fetch_extern.sh
#
# Requires: git + network access. Two directories that upstream vendors directly
# (extern/args, extern/ThreadPool) ARE included in this package already.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXT="$HERE/extern"
mkdir -p "$EXT"

# name | url | pinned commit
DEPS=(
  "bullet3|https://github.com/bulletphysics/bullet3.git|63c4d67e337017f9d8b298c900e9aabdb69296e7"
  "glfw|https://github.com/glfw/glfw.git|dbadda26835ec5089ef922e6c290bcf58cf12056"
  "PEGTL|https://github.com/taocpp/PEGTL.git|54a2e32bf4593ed86782b4882702286cc8d621f9"
  "lodepng|https://github.com/lvandeve/lodepng.git|c572511174ce6864574acda70cb0cbe9ec39e23b"
  "tinyxml2|https://github.com/leethomason/tinyxml2.git|3324d04d58de9d5db09327db6442f075e519f11b"
  "pybind11|https://github.com/pybind/pybind11.git|d36f5dd5a4ee012e7969617ff67c4fd816bdc927"
  "eigen|https://github.com/eigenteam/eigen-git-mirror.git|36b95962756c1fce8e29b1f8bc45967f30773c00"
)

for d in "${DEPS[@]}"; do
  IFS='|' read -r name url sha <<< "$d"
  dst="$EXT/$name"
  if [ -e "$dst/.git" ] || [ -n "$(ls -A "$dst" 2>/dev/null || true)" ]; then
    echo ">>> $name already present, skipping"
    continue
  fi
  echo ">>> cloning $name @ ${sha:0:10}"
  git clone --quiet "$url" "$dst"
  git -C "$dst" checkout --quiet "$sha"
  git -C "$dst" submodule update --init --recursive --quiet || true
done
echo ">>> all third-party dependencies are in $EXT"
