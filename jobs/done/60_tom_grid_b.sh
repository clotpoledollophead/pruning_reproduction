# TOM-Pruning (NeurIPS'26) lambda_m/sigma grid search, part b: no value in paper or official repo.
# Qwen3-4B-Base, 70% unstructured (paper main setting), select by C4-validation PPL (held-out); resumable.
set -e
cd /workspace/S115065538/pruning_reproduction
~/venvs/prune_slicegpt/bin/python runners/tom_grid.py --grid 1e-05:0.5,0.0001:0.5,0.001:0.5,0.01:0.5,0.1:0.5,1.0:0.5,1e-05:1.0,0.0001:1.0,0.001:1.0,0.01:1.0,0.1:1.0,1.0:1.0
