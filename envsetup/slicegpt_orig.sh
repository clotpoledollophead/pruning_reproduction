# SliceGPT with the repo's own pins (pyproject.toml: transformers==4.41.0, datasets==2.18.0, torch>=2.10, lm-eval==0.4.1)
# Used for the paper-model sanity runs (OPT / Phi-2), whose adapters do not work with transformers 4.53.
set -ex
UV=~/venvs/bnb/bin/uv
R=/workspace/S115065538/pruning_reproduction
$UV venv --allow-existing -p 3.11 ~/venvs/prune_slicegpt_orig
export VIRTUAL_ENV=~/venvs/prune_slicegpt_orig
$UV pip install "torch==2.10.*" --index-url https://download.pytorch.org/whl/cu128
$UV pip install "transformers==4.41.0" "datasets==2.18.0" "lm-eval==0.4.1" "peft==0.6.2" accelerate ml-collections numpy tqdm wandb sentencepiece
$UV pip install -e $R/TransformerCompression --no-deps
cd /tmp && $VIRTUAL_ENV/bin/python -c "import torch, transformers, slicegpt, lm_eval; print('IMPORT OK', torch.__version__, transformers.__version__)"
echo DONE
