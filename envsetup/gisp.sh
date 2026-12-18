set -ex; source $(dirname $0)/common.sh
$UV venv --clear -p 3.10 ~/venvs/prune_gisp
export VIRTUAL_ENV=~/venvs/prune_gisp
$UV pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
grep -vE "^(torch|torchaudio|torchvision|transformers|accelerate|datasets|nvidia-|triton|lm.eval|lm_eval|tokenizers|huggingface.hub|safetensors|peft|fsspec|numpy|pandas|pyarrow)" $R/GISP/requirements.txt > /tmp/claude-1047/s/355463324053/scratchpad/gisp_req.txt
$UV pip install -r /tmp/claude-1047/s/355463324053/scratchpad/gisp_req.txt $COMMON peft
echo DONE
