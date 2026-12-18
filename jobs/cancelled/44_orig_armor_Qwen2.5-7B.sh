# Paper-model sanity check. ARMOR (ICLR'26) scripts/replicate/compress_qwen.bash settings on Qwen2.5-7B (README results model):
# 2:4, block 128, 20000 iters, 128 x 8192 calibration (SlimPajama-6B instead of the removed SlimPajama-627B).
# Eval = ARMOR's scripts/evaluation/pretrain_evaluation.bash task list (few-shot), for both dense and pruned model.
set -e
cd /workspace/S115065538/pruning_reproduction/ARMOR
PY=~/venvs/prune_armor/bin/python
M=Qwen/Qwen2.5-7B
RUN=repro
CAL=../LLM_data/$M/hessian_diag/SlimPajama-6B/n_samples_128_ctx_len_8192/seed_0
[ -f $CAL/.repro_complete ] || rm -rf "$CAL"
$PY scripts/calibration_data_generation/generate.py --model $M --dataset config/dataset/SlimPajama-6B.yaml \
  --seqlen 8192 --n_samples 128 --seed 0 --forward_batch_size 1 --log_object hessian_diag \
  --save_path "../LLM_data" --save_weights --save_calibration_data
touch $CAL/.repro_complete
$PY -u ParallelCompress.py base_model=$M log_wandb=False compress=ARMOR run_name=BlockPrune/128_20000/$RUN \
  compress.compression_config.block_diagonal_config.block_size=128 \
  +compress.compression_config.naive_compression_config.compression_config.pattern=[2,4] \
  compress.compression_config.training_config.n_iters=20000 \
  "datasets=[{dataset_config:SlimPajama-6B,n_samples:128,ctx_len:8192}]"
OUT=models/$M/compressed/BlockPrune/128_20000/$RUN
$PY -u scripts/misc/generate_non_compressed_model.py $M $OUT
EV=/workspace/S115065538/pruning_reproduction/results/orig/armor_Qwen2.5-7B
export HF_ALLOW_CODE_EVAL=1
for tag in dense pruned; do
  P=$M; [ $tag = pruned ] && P=$PWD/$OUT/non_compressed_model
  for ts in mmlu:5 gsm8k:8 arc_challenge:25 hellaswag:0 bbh:3 winogrande:5 gpqa_main_n_shot:5; do
    t=${ts%%:*}; n=${ts##*:}
    ~/venvs/prune_armor/bin/lm_eval --model hf --model_args pretrained=$P --tasks $t --num_fewshot $n \
      --batch_size auto --confirm_run_unsafe_code --output_path $EV/$tag/${t}_${n}.json
  done
done
