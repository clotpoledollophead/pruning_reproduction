set -ex; source $(dirname $0)/common.sh
$UV venv -p 3.12 ~/venvs/prune_slicegpt
export VIRTUAL_ENV=~/venvs/prune_slicegpt
$UV pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
$UV pip install $COMMON ml-collections numpy tqdm wandb
$UV pip install -e $R/TransformerCompression --no-deps
echo DONE
