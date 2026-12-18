set -ex; source $(dirname $0)/common.sh
$UV venv -p 3.10 ~/venvs/prune_langprune
export VIRTUAL_ENV=~/venvs/prune_langprune
$UV pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
$UV pip install $COMMON numpy tqdm scipy huggingface_hub
$UV pip install -e $R/LangPrune --no-deps
echo DONE
