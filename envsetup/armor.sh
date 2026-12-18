set -ex; source $(dirname $0)/common.sh
$UV venv -p 3.13 ~/venvs/prune_armor
export VIRTUAL_ENV=~/venvs/prune_armor
$UV pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
$UV pip install -r $R/ARMOR/requirements_main.txt lm_eval==0.4.9 sentencepiece protobuf
echo DONE
