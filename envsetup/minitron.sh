set -ex; source $(dirname $0)/common.sh
$UV venv --allow-existing -p 3.12 ~/venvs/prune_minitron
export VIRTUAL_ENV=~/venvs/prune_minitron
SP=~/venvs/prune_minitron/lib/python3.12/site-packages
export CUDNN_PATH=$SP/nvidia/cudnn NVTE_FRAMEWORK=pytorch MAX_JOBS=16
export CPATH=$SP/nvidia/cudnn/include:$SP/nvidia/nccl/include:$SP/nvidia/cublas/include:$SP/nvidia/cuda_runtime/include:$SP/nvidia/cuda_nvrtc/include:$CPATH
export LIBRARY_PATH=$SP/nvidia/cudnn/lib:$SP/nvidia/nccl/lib:$LIBRARY_PATH
export CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH
$UV pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
$UV pip install setuptools wheel pybind11 ninja packaging "nvidia-cudnn-cu12>=9.12,<10"
$UV pip install "transformer_engine[pytorch]" --no-build-isolation
TORCH_CUDA_ARCH_LIST=8.0 $UV pip install "fast-hadamard-transform @ git+https://github.com/Dao-AILab/fast-hadamard-transform.git" --no-build-isolation
$UV pip install megatron-bridge --no-build-isolation
$UV pip install -e "$R/Model-Optimizer[hf]"
$UV pip install lm_eval==0.4.9 sentencepiece protobuf
python -c "import megatron.bridge, modelopt, transformer_engine; print('IMPORT OK')"
echo DONE
