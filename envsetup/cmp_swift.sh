# Swift-SVD (ICML'26) + D2Quant (NeurIPS'26): both pin transformers 4.57.3; Swift-SVD pins torch 2.8.0 / lm-eval 0.4.9
# (D2Quant pins torch 2.2.1 / lm-eval 0.4.12; one shared env with torch 2.8.0). fast-hadamard-transform built for D2Quant.
# Zero-Sum SVD (ICML'26) pins transformers 4.35.2 (no Qwen3), so it also runs here.
set -ex; source $(dirname $0)/common.sh
$UV venv --allow-existing -p 3.12 ~/venvs/cmp_swift
export VIRTUAL_ENV=~/venvs/cmp_swift
$UV pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
$UV pip install transformers==4.57.3 lm-eval==0.4.9 accelerate==1.14.0 datasets==3.6.0 huggingface_hub numpy tqdm \
  matplotlib sentencepiece protobuf scipy ninja packaging wheel setuptools
# D2Quant CUDA extension (git submodule); CUDA toolkit must match torch's cu128
R=$(cd $(dirname $0)/.. && pwd)
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.8} PATH=${CUDA_HOME:-/usr/local/cuda-12.8}/bin:$PATH TORCH_CUDA_ARCH_LIST=8.0 \
  $UV pip install --no-build-isolation -e $R/compression/D2Quant/fast-hadamard-transform
# D2Quant calibration data (save_to_disk layout read via D2QUANT_DATA_ROOT; runners/run_d2quant.py sets it)
~/venvs/cmp_swift/bin/python $R/compression/D2Quant/prepare_data.py --data_root $R/compression/data_d2quant --datasets wikitext,c4
echo DONE
