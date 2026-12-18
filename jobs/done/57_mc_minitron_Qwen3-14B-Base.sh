# [mc rerun] eval prompts from prompt-samples/task_data.py (letter-choice format, letter loglikelihood);
# results -> results_mc/. Everything else identical to the original job.
# eval-only: reuses the pruned HF checkpoint saved by the original job
set -e
export UNIFIED_EVAL_PROMPT=mc
cd /workspace/S115065538/pruning_reproduction
OUT=/workspace/S115065538/pruning_reproduction/outputs/minitron/Qwen3-14B-Base-pruned
~/venvs/prune_slicegpt/bin/python unified_eval/unified_eval.py --model $OUT --method Minitron \
  --out results_mc/minitron/Qwen3-14B-Base.json
