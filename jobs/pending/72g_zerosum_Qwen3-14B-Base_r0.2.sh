# Zero-Sum SVD (ICML'26), official code compression/Zero-Sum-SVD (37e73f6) + [repro] Qwen layer lookup;
# scripts/run_multistage.sh settings (6 stages, pull-subspace, no remap / no 8-bit), WikiText-2 256x2048 seed 3.
# MC eval only; the repo's final checkpoint is deleted after eval.
set -e
cd /workspace/S115065538/pruning_reproduction
~/venvs/cmp_swift/bin/python runners/run_zerosum.py --model Qwen/Qwen3-14B-Base --ratio 0.2 --out results_mc/zerosum/Qwen3-14B-Base_r0.2.json
