set -e
cd /workspace/S115065538/pruning_reproduction/GISP
export GISP_ROOT=$PWD GISP_UNIFIED_EVAL_DIR=/workspace/S115065538/pruning_reproduction/results/_smoke/gisp GISP_STOP_AFTER_LAST_EVAL=1 UNIFIED_EVAL_LIMIT=20
~/venvs/prune_gisp/bin/python main.py --config_path external_code/GISP/script/GISP/c4_qwen3/smoke_qwen3_1.7b.yml
