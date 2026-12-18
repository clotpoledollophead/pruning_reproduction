# [mc rerun] eval prompts from prompt-samples/task_data.py (letter-choice format, letter loglikelihood);
# results -> results_mc/. Everything else identical to the original job.
# eval-only: reuses the pruned checkpoint saved by the original job (pruning is independent of eval prompts)
set -e
export UNIFIED_EVAL_PROMPT=mc
cd /workspace/S115065538/pruning_reproduction
NAME=langprune_Qwen3-8B-Base_sp50_max
~/venvs/prune_langprune/bin/python runners/eval_pickled_model.py --ckpt LangPrune/prune_log/$NAME/pytorch_model.bin \
  --repo_path /workspace/S115065538/pruning_reproduction/LangPrune \
  --sparsity 0.5 --method Lang-Prune --model Qwen/Qwen3-8B-Base --out results_mc/langprune/Qwen3-8B-Base.json
