# [mc rerun] eval prompts from prompt-samples/task_data.py (letter-choice format, letter loglikelihood);
# results -> results_mc/. Everything else identical to the original job.
# SliceGPT (ICLR'24): paper default 25% slicing, WikiText-2 calibration 1024 x 2048 tokens, PCA orientation.
# bf16 instead of repo-default fp16 (Qwen3 activations overflow fp16); Qwen3 adapter added in src/slicegpt/adapters/qwen3_adapter.py
set -e
export UNIFIED_EVAL_PROMPT=mc
cd /workspace/S115065538/pruning_reproduction/TransformerCompression/experiments
BASE=$(ls -d /workspace/models/hub/models--Qwen--Qwen3-14B-Base/snapshots/*)
~/venvs/prune_slicegpt/bin/python ../../runners/run_slicegpt_qwen3.py --model Qwen/Qwen3-14B-Base --model-path "$BASE" \
  --sparsity 0.25 --cal-dataset wikitext2 --cal-nsamples 1024 --cal-max-seqlen 2048 --cal-batch-size 4 --dtype bf16 \
  --device cuda:0 --no-wandb --save-dir /workspace/S115065538/pruning_reproduction/outputs/slicegpt/Qwen3-14B-Base \
  --out /workspace/S115065538/pruning_reproduction/results_mc/slicegpt/Qwen3-14B-Base.json --hf_model Qwen/Qwen3-14B-Base
