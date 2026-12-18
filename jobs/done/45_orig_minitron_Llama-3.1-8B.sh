# Model check for Minitron. The NeurIPS'24 paper's Nemotron-4-15B was never released; this uses Llama-3.1-8B from the
# follow-up report (LLM Pruning and Distillation in Practice), pruned to 4.5e9 params like Llama-3.1-Minitron-4B.
# Pruning only, NO distillation -> not comparable to the released Minitron numbers (they are after KD).
set -e
cd /workspace/S115065538/pruning_reproduction/Model-Optimizer/examples/megatron_bridge
OUT=/workspace/S115065538/pruning_reproduction/outputs/orig/minitron_Llama-3.1-8B-pruned
~/venvs/prune_minitron/bin/torchrun --nproc_per_node 1 prune_minitron.py --pp_size 1 \
  --hf_model_name_or_path meta-llama/Llama-3.1-8B --prune_target_params 4.5e9 \
  --hparams_to_skip num_attention_heads --calib_dataset_name c4 \
  --prune_intermediate_ckpt $OUT.scores --output_hf_path $OUT
cd /workspace/S115065538/pruning_reproduction
~/venvs/prune_slicegpt/bin/python -c "import sys;from transformers import AutoTokenizer;AutoTokenizer.from_pretrained(sys.argv[1]).save_pretrained(sys.argv[2])" meta-llama/Llama-3.1-8B $OUT
~/venvs/prune_slicegpt/bin/python unified_eval/unified_eval.py --model $OUT --method Minitron \
  --out results/orig/minitron_Llama-3.1-8B.json
