# [mc rerun] eval prompts from prompt-samples/task_data.py (letter-choice format, letter loglikelihood);
# results -> results_mc/. Everything else identical to the original job.
# eval-only: reuses the pruned checkpoint saved by the original job (pruning is independent of eval prompts)
set -e
export UNIFIED_EVAL_PROMPT=mc
cd /workspace/S115065538/pruning_reproduction
NAME=llmpruner_Qwen3-14B-Base_r025
~/venvs/prune_langprune/bin/python runners/eval_pickled_model.py --ckpt LangPrune/prune_log/$NAME/pytorch_model.bin \
  --repo_path /workspace/S115065538/pruning_reproduction/LangPrune \
  --sparsity 0.25 --method LLM-Pruner --model Qwen/Qwen3-14B-Base --out results_mc/llmpruner/Qwen3-14B-Base.json
