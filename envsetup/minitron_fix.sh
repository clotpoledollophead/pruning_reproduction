set -ex; source $(dirname $0)/common.sh
export VIRTUAL_ENV=~/venvs/prune_minitron
SP=$VIRTUAL_ENV/lib/python3.12/site-packages
export CUDNN_PATH=$SP/nvidia/cudnn NVTE_FRAMEWORK=pytorch MAX_JOBS=16 TORCH_CUDA_ARCH_LIST=8.0 NVTE_CUDA_ARCHS=80
export CPATH=$SP/nvidia/cudnn/include:$SP/nvidia/nccl/include:$SP/nvidia/cublas/include:$SP/nvidia/cuda_runtime/include:$SP/nvidia/cuda_nvrtc/include:$CPATH
export LIBRARY_PATH=$SP/nvidia/cudnn/lib:$SP/nvidia/nccl/lib:$LIBRARY_PATH
export CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH
$UV pip install "torch==2.10.*" --index-url https://download.pytorch.org/whl/cu128
TV=$($VIRTUAL_ENV/bin/python -c "import torch;print(torch.__version__.split('+')[0])")
echo "torch==$TV" > /tmp/claude-1047/s/355463324053/scratchpad/torch_pin.txt
export UV_CONSTRAINT=/tmp/claude-1047/s/355463324053/scratchpad/torch_pin.txt
$UV pip install "nvidia-cudnn-cu12>=9.12,<10"
$UV pip install --reinstall --no-cache "transformer_engine[pytorch]" --no-build-isolation
$UV pip install --reinstall --no-cache "fast-hadamard-transform @ git+https://github.com/Dao-AILab/fast-hadamard-transform.git" --no-build-isolation
$UV pip install megatron-bridge --no-build-isolation
$UV pip install -e "$R/Model-Optimizer[hf]" --no-build-isolation
cd /tmp && $VIRTUAL_ENV/bin/python -c "import torch, megatron.bridge, modelopt, transformer_engine.pytorch; print('IMPORT OK', torch.__version__)"
echo DONE

# --- manual follow-up fixes applied 2026-12-14 (after the above left TE unimportable) ---
# uv pip uninstall transformer-engine-cu13 nvidia-cudnn-cu13          # keep everything cu12 (torch 2.10.0+cu128)
# uv pip install --no-deps --reinstall transformer-engine-cu12==2.21.0 "nvidia-cudnn-cu12>=9.12,<10"   # TE needs cuDNN>=9.12 (torch pins 9.10)
# uv pip install --no-deps megatron-core==0.19.2                        # megatron-bridge 0.6.2 needs newer mcore than 0.13.1
# uv pip uninstall nvidia-resiliency-ext                                # 0.4.1 < required 0.6.0 (async ckpt only; unused on 1 GPU)
# uv pip install --no-deps "numpy>=2,<2.3"   # pyarrow needs numpy>=2
# Source patches marked [repro] in Model-Optimizer:
#   examples/megatron_bridge/prune_minitron.py: provider_overrides gradient_accumulation_fusion=False (needs APEX; as in quantize.py)
#   modelopt/torch/utils/dataset_utils.py: c4 path "c4" -> "allenai/c4" (legacy script repo unsupported by datasets>=4)
# Smoke test OK 2026-12-14: Qwen3-0.6B-Base -> 423M params, loads in transformers 4.53 after re-saving the tokenizer.
