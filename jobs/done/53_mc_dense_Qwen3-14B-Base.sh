# [mc rerun] eval prompts from prompt-samples/task_data.py (letter-choice format, letter loglikelihood);
# results -> results_mc/. Everything else identical to the original job.
set -e
export UNIFIED_EVAL_PROMPT=mc
cd /workspace/S115065538/pruning_reproduction
~/venvs/prune_langprune/bin/python unified_eval/unified_eval.py --model Qwen/Qwen3-14B-Base --out results_mc/dense/Qwen3-14B-Base.json
