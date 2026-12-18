# GISP (ACL'26): C4 2000 x 256 calibration, global first-order structural importance, iterative linear schedule
# (112 iters for 4B/8B, 280 for 14B as for 13B in the paper). Unified eval at 20/30/40/50% parameter sparsity
# (GISP's eval_intermediate); trajectory stops after the 50% point.
set -e
cd /workspace/S115065538/pruning_reproduction/GISP
export GISP_ROOT=$PWD GISP_UNIFIED_EVAL_DIR=/workspace/S115065538/pruning_reproduction/results/gisp/Qwen3-14B-Base GISP_STOP_AFTER_LAST_EVAL=1
~/venvs/prune_gisp/bin/python main.py --config_path external_code/GISP/script/GISP/c4_qwen3/GISPv2_0_qwen3_14b_c4.yml
