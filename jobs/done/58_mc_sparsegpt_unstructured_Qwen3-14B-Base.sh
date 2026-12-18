# [mc rerun] eval prompts from prompt-samples/task_data.py (letter-choice format, letter loglikelihood);
# results -> results_mc/. Everything else identical to the original job.
# SparseGPT (ICML'23): paper setting 50% sparsity (unstructured), 128 C4 samples x 2048 tokens, seed 0,
# official code from ARMOR/wanda-main (Wanda repo incl. its SparseGPT port, updated for current transformers); bf16 (Qwen3 overflows fp16).
set -e
export UNIFIED_EVAL_PROMPT=mc
cd /workspace/S115065538/pruning_reproduction
export HF_MODULES_CACHE=$HOME/.cache/hf_modules
~/venvs/prune_slicegpt/bin/python runners/run_wanda_sparsegpt.py --model Qwen/Qwen3-14B-Base --method sparsegpt \
  --sparsity_type unstructured --sparsity_ratio 0.5 --nsamples 128 --seqlen 2048 --seed 0 \
  --out results_mc/sparsegpt/Qwen3-14B-Base_unstructured.json
