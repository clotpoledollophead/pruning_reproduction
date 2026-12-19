# D²Quant (NeurIPS'26), official code compression/D2Quant (28f274e), release CLI = full method (asym GPTAQ +
# groupwise Hadamard + DSQ + DAC), group 128, WikiText-2 128x2048 seed 0 (repo defaults). MC eval only, no checkpoints.
set -e
cd /workspace/S115065538/pruning_reproduction
~/venvs/cmp_swift/bin/python runners/run_d2quant.py --out results_mc/d2quant/Qwen3-14B-Base_w2.json -- \
  --model Qwen/Qwen3-14B-Base --bits 2 --group-size 128 --dsq --dac --log-dir logs/d2quant
