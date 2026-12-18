# Swift-SVD (ICML'26) + D2Quant (NeurIPS'26): both pin transformers 4.57.3; Swift-SVD pins torch 2.8.0 / lm-eval 0.4.9
# (D2Quant pins torch 2.2.1 / lm-eval 0.4.12; one shared env with torch 2.8.0). fast-hadamard-transform built for D2Quant.
set -ex; source $(dirname $0)/common.sh
$UV venv --allow-existing -p 3.12 ~/venvs/cmp_swift
export VIRTUAL_ENV=~/venvs/cmp_swift
$UV pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
$UV pip install transformers==4.57.3 lm-eval==0.4.9 accelerate==1.14.0 datasets==3.6.0 huggingface_hub numpy tqdm \
  matplotlib sentencepiece protobuf scipy ninja packaging wheel setuptools
echo DONE
