#!/bin/bash
# Rebuild every upstream clone at the exact commit we used, then apply our changes.
# Run from the project root: bash third_party/restore.sh
set -e
cd "$(dirname "$0")/.."
for d in third_party/*/; do
  [ -f "$d/UPSTREAM.txt" ] || continue
  path=$(sed -n 's/^path: //p' "$d/UPSTREAM.txt")
  url=$(sed -n 's/^upstream: //p' "$d/UPSTREAM.txt")
  commit=$(sed -n 's/^commit: //p' "$d/UPSTREAM.txt")
  if [ ! -d "$path/.git" ]; then git clone -q "$url" "$path"; fi
  git -C "$path" checkout -q "$commit"
  git -C "$path" submodule update --init -q  # D2Quant: fast-hadamard-transform
  if [ -f "$d/repro.patch" ]; then
    git -C "$path" apply --check "$(pwd)/$d/repro.patch" 2>/dev/null && git -C "$path" apply "$(pwd)/$d/repro.patch" \
      || echo "  (patch already applied or conflicts: $path)"
  fi
  if [ -d "$d/added" ]; then cp -r "$d/added/." "$path/"; fi
  echo "ok  $path @ ${commit:0:7}"
done
