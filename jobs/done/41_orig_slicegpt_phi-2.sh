# Paper-model sanity check. SliceGPT (ICLR'24) zero-shot table: Phi-2, 25% slicing, WikiText-2 calibration 1024 x 2048, fp16.
# Repo-pinned env (transformers 4.41.0, lm-eval 0.4.1); paper's own eval script (piqa hellaswag arc_e arc_c winogrande, 0-shot).
set -e
export HF_MODULES_CACHE=$HOME/.cache/hf_modules
cd /workspace/S115065538/pruning_reproduction/TransformerCompression/experiments
OUT=/workspace/S115065538/pruning_reproduction/outputs/orig/slicegpt_phi-2
[ -f $OUT/phi-2_0.25.pt ] || ~/venvs/prune_slicegpt_orig/bin/python run_slicegpt.py --model microsoft/phi-2 --sparsity 0.25 \
  --cal-dataset wikitext2 --cal-nsamples 1024 --cal-max-seqlen 2048 --cal-batch-size 16 --dtype fp16 \
  --device cuda:0 --no-wandb --ppl-eval-batch-size 8 --save-dir $OUT
mkdir -p $OUT/lm_eval
~/venvs/prune_slicegpt_orig/bin/python run_lm_eval.py --model microsoft/phi-2 --sliced-model-path $OUT --sparsity 0.25 \
  --no-wandb --batch-size 32 --save-dir $OUT/lm_eval
