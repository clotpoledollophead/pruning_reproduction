# backfill efficiency metrics for the Lang-Prune 14B model (its eval started before inference timing was added)
cd /workspace/S115065538/pruning_reproduction
~/venvs/prune_langprune/bin/python runners/eval_pickled_model.py --ckpt LangPrune/prune_log/langprune_Qwen3-14B-Base_sp50_max/pytorch_model.bin \
  --repo_path /workspace/S115065538/pruning_reproduction/LangPrune --method Lang-Prune --model Qwen/Qwen3-14B-Base \
  --out results/langprune/Qwen3-14B-Base.json --add_inference_only
