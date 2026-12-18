# Paper-model sanity check. Lang-Prune (COLM'26) scripts/run_qwen.sh unchanged: Qwen3-8B, 50% sparsity, Max aggregation,
# mC4 validation PPL on 25 languages. Paper (Table 25, "9 refs"): Core-9 avg 18.34, other-16 avg ~13.46, All-25 avg 15.22.
set -e
cd /workspace/S115065538/pruning_reproduction/LangPrune
export PATH=$HOME/venvs/prune_langprune/bin:$PATH
python scripts/download_mc4.py --all  # train+validation: the PPL loader reads both shards per language
BASE_MODEL=$(python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-8B', cache_dir='/workspace/S115065538/hf_cache'))" | tail -1)
export BASE_MODEL
bash scripts/run_qwen.sh
