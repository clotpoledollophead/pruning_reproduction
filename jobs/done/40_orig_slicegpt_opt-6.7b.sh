# Paper-model sanity check. SliceGPT (ICLR'24) Table 1: OPT-6.7B, 25% slicing, WikiText-2 calibration 1024 x 2048, fp16.
# Repo-pinned env (transformers 4.41.0); metric = WikiText-2 PPL printed by run_slicegpt.py ("After rotating and slicing").
set -e
export HF_MODULES_CACHE=$HOME/.cache/hf_modules
cd /workspace/S115065538/pruning_reproduction/TransformerCompression/experiments
~/venvs/prune_slicegpt_orig/bin/python run_slicegpt.py --model facebook/opt-6.7b --sparsity 0.25 \
  --cal-dataset wikitext2 --cal-nsamples 1024 --cal-max-seqlen 2048 --cal-batch-size 16 --dtype fp16 \
  --device cuda:0 --no-wandb --ppl-eval-batch-size 8
