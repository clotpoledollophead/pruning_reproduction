# TOM-Pruning (NeurIPS'26), official code github.com/hjc1002/TOM + [repro] patches (Qwen3, N:M); paper settings:
# 128 C4 x 4096 tokens, seed 0, no weight update; settings 40/50/60/70% unstructured, 2:4, 4:8 (paper Sec. 5.1).
# lambda_m/sigma from the 4B grid search (60_tom_grid_*), same for all models. MC (letter-choice) eval suite only (user request 12-17).
set -e
cd /workspace/S115065538/pruning_reproduction
export HF_MODULES_CACHE=$HOME/.cache/hf_modules
until P=$(~/venvs/prune_slicegpt/bin/python runners/tom_best.py 25); do echo "waiting for grid"; sleep 120; done
set -- $P; echo "[repro] lambda_m=$1 sigma=$2"
~/venvs/prune_slicegpt/bin/python runners/run_tom.py --model Qwen/Qwen3-14B-Base --sparsity_type unstructured --sparsity_ratio 0.5 --lambda_m $1 --sigma $2 \
  --out_mc results_mc/tom/Qwen3-14B-Base_sp0.5.json
