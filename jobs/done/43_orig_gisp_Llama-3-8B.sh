# Paper-model sanity check. GISP (ACL'26) official c4/GISPv2_0_llama3_8b_c4.yml; only paths changed, wandb off, ppl on.
# Paper (README, Tables 4/5, 40% pruning, C4 calibration): PPL 46.10. GISP's own eval (lm_eval + ppl) at 20/30/40/50%.
set -e
export HF_MODULES_CACHE=$HOME/.cache/hf_modules
cd /workspace/S115065538/pruning_reproduction/GISP
export GISP_ROOT=$PWD GISP_STOP_AFTER_LAST_EVAL=1
~/venvs/prune_gisp/bin/python main.py --config_path external_code/GISP/script/GISP/c4_repro/GISPv2_0_llama3_8b_c4.yml
