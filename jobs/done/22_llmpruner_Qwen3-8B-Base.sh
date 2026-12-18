# LLM-Pruner (NeurIPS'23), README hf_prune.py default: pruning_ratio 0.25, block-wise, Taylor (param_first) importance,
# prune layers 4..L-2 (README 4..30 for 32-layer LLaMA -> 4..34 for 36 layers), 10 BookCorpus samples x 64 tokens, no LoRA recovery.
# Run via the Qwen3-capable LLM-Pruner fork inside LangPrune (multi_lang_important off; LLMPRUNER_BOOKCORPUS restores the original calibration).
set -e
for i in $(seq 60); do [ "$(nvidia-smi -i ${CUDA_VISIBLE_DEVICES:-0} --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ] && break; sleep 10; done
cd /workspace/S115065538/pruning_reproduction/LangPrune
export HF_MODULES_CACHE=$HOME/.cache/hf_modules LLMPRUNER_BOOKCORPUS=1
BASE=$(ls -d /workspace/models/hub/models--Qwen--Qwen3-8B-Base/snapshots/*)
NAME=llmpruner_Qwen3-8B-Base_r025
~/venvs/prune_langprune/bin/python main.py --base_model "$BASE" --save_ckpt_log_name $NAME \
  --pruning_ratio 0.25 --block_wise \
  --block_attention_layer_start 4 --block_attention_layer_end 34 \
  --block_mlp_layer_start 4 --block_mlp_layer_end 34 \
  --pruner_type taylor --num_examples 10 --seqlen 64 --save_model
cd ..
~/venvs/prune_langprune/bin/python runners/eval_pickled_model.py --ckpt LangPrune/prune_log/$NAME/pytorch_model.bin \
  --repo_path /workspace/S115065538/pruning_reproduction/LangPrune \
  --sparsity 0.25 --method LLM-Pruner --model Qwen/Qwen3-8B-Base --out results/llmpruner/Qwen3-8B-Base.json
