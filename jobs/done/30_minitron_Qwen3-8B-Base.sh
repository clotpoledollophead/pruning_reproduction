# Minitron (NeurIPS'24) via NVIDIA ModelOpt + Megatron-Bridge (official implementation), no KD.
# NAS auto-prune to 6e9 params; ModelOpt defaults: max 40% width / 20% depth, top-10 candidates by MMLU(10%),
# skip num_attention_heads (as in the ModelOpt Qwen3 example). Calibration: c4, 1024 x 4096
# (default nvidia/Nemotron-Post-Training-Dataset-v2 is gated and not accessible to this account).
set -e
cd /workspace/S115065538/pruning_reproduction/Model-Optimizer/examples/megatron_bridge
OUT=/workspace/S115065538/pruning_reproduction/outputs/minitron/Qwen3-8B-Base-pruned
~/venvs/prune_minitron/bin/torchrun --nproc_per_node 1 --master_port 29512 prune_minitron.py --pp_size 1 \
  --hf_model_name_or_path Qwen/Qwen3-8B-Base --prune_target_params 6e9 \
  --hparams_to_skip num_attention_heads --calib_dataset_name c4 \
  --prune_intermediate_ckpt $OUT.scores --output_hf_path $OUT
cd /workspace/S115065538/pruning_reproduction
# pruning leaves the tokenizer unchanged; re-save it with transformers 4.53 (the 5.x-saved tokenizer_config does not load in 4.53)
~/venvs/prune_slicegpt/bin/python -c "import sys;from transformers import AutoTokenizer;AutoTokenizer.from_pretrained(sys.argv[1]).save_pretrained(sys.argv[2])" Qwen/Qwen3-8B-Base $OUT
# eval in the transformers-4.53 env used by the other methods (minitron env has transformers 5.x)
~/venvs/prune_slicegpt/bin/python unified_eval/unified_eval.py --model $OUT --method Minitron \
  --out results/minitron/Qwen3-8B-Base.json
