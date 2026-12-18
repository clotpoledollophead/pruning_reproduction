# Lang-Prune (COLM'26): paper Qwen3 setting = 50% sparsity, Max aggregation, 9 calibration languages x 100 seqs x 128 tok
set -e
cd /workspace/S115065538/pruning_reproduction/LangPrune
BASE=$(ls -d /workspace/models/hub/models--Qwen--Qwen3-4B-Base/snapshots/*)
NAME=langprune_Qwen3-4B-Base_sp50_max
~/venvs/prune_langprune/bin/python main.py --base_model "$BASE" --save_ckpt_log_name $NAME \
  --pruning_ratio 0.5 --block_wise --global_pruning \
  --block_attention_layer_start 0 --block_attention_layer_end 36 \
  --block_mlp_layer_start 0 --block_mlp_layer_end 36 \
  --multi_lang_important True --merge_methods max \
  --calibration_languages ar iw cs ru de en es id zh \
  \
  --num_examples 100 --save_model
cd ..
~/venvs/prune_langprune/bin/python runners/eval_pickled_model.py --ckpt LangPrune/prune_log/$NAME/pytorch_model.bin \
  --repo_path /workspace/S115065538/pruning_reproduction/LangPrune \
  --sparsity 0.5 --method Lang-Prune --model Qwen/Qwen3-4B-Base --out results/langprune/Qwen3-4B-Base.json
