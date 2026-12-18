# ARMOR (ICLR'26): settings from scripts/replicate/compress_qwen.bash — 2:4, block_size 128, n_iters 20000,
# SlimPajama-6B (sample of the removed SlimPajama-627B) 128 x 8192 calibration. conda activation bypassed (venv ~/venvs/prune_armor); wandb off.
set -e
cd /workspace/S115065538/pruning_reproduction/ARMOR
PY=~/venvs/prune_armor/bin/python
M=Qwen/Qwen3-14B-Base
RUN=repro
# generate.py skips if dataset_config.yaml exists, but writes it before generating -> use our own completion marker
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
cd ..
$PY unified_eval/unified_eval.py --model ARMOR/$OUT/non_compressed_model --method ARMOR \
  --out results/armor/Qwen3-14B-Base.json
