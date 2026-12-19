# Swift-SVD (ICML'26), official code compression/Swift-SVD (58f5771), uniform rank allocation (run_uniform.sh):
# C4 256x2048 seed 42, fp16; ratios 0.8/0.6/0.4 (params kept) from one SVD pass; MC eval only, no checkpoints.
set -e
cd /workspace/S115065538/pruning_reproduction
~/venvs/cmp_swift/bin/python runners/run_swiftsvd.py --model Qwen/Qwen3-14B-Base --ratios 0.8,0.6,0.4
