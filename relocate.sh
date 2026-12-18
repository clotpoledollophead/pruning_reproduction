#!/bin/bash
# Job scripts, runners and configs use the absolute paths of the original machine. Rewrite them for yours.
# Usage (from the project root, after third_party/restore.sh):
#   bash relocate.sh <new_project_root> <new_hf_home>
# e.g. bash relocate.sh /data/me/pruning_reproduction /data/hf
# Virtualenvs are referenced as ~/venvs/<name> and need no change.
set -e
NEW_ROOT=${1:?new project root}; NEW_HF=${2:?new HF_HOME}
OLD_ROOT=/workspace/S115065538/pruning_reproduction
OLD_HF=/workspace/models
OLD_CACHE=/workspace/S115065538/hf_cache   # cache_dir used by the Lang-Prune paper-model check
files=$(grep -rlE "$OLD_ROOT|$OLD_HF|$OLD_CACHE" --include=*.sh --include=*.py --include=*.yml --include=*.yaml \
        jobs runners unified_eval envsetup *.py ARMOR GISP LangPrune LLM-Pruner Minitron Model-Optimizer \
        TransformerCompression TOM 2>/dev/null || true)
for f in $files; do
  sed -i "s#$OLD_ROOT#$NEW_ROOT#g; s#$OLD_CACHE#$NEW_HF/hub#g; s#$OLD_HF#$NEW_HF#g" "$f"
done
echo "rewrote $(echo "$files" | wc -w) files"
