"""Wanda (ICLR'24) / SparseGPT (ICML'23) on Qwen3, then unified eval on the in-memory model.

Pruning code: ARMOR/wanda-main (official Wanda repo, which also contains the official-port SparseGPT; ARMOR's copy is
updated for current transformers). Paper settings: 128 C4 samples x 2048 tokens, seed 0, 50% unstructured or 2:4,
layer-wise uniform sparsity, no weight update for Wanda (SparseGPT: OBS update, percdamp 0.01, blocksize 128).
Model is loaded in bf16 instead of the repo's fp16 because Qwen3 activations overflow fp16.
"""
import argparse, os, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

R = "/workspace/S115065538/pruning_reproduction"
sys.path.insert(0, f"{R}/ARMOR/wanda-main")
sys.path.insert(0, f"{R}/unified_eval")
from lib.prune import prune_wanda, prune_sparsegpt, check_sparsity  # noqa: E402
from unified_eval import evaluate  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--method", choices=["wanda", "sparsegpt"], required=True)
ap.add_argument("--sparsity_type", choices=["unstructured", "2:4"], required=True)
ap.add_argument("--sparsity_ratio", type=float, default=0.5)
ap.add_argument("--nsamples", type=int, default=128)
ap.add_argument("--seqlen", type=int, default=2048)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args()
a.use_variant = False  # Wanda paper main setting (per-output comparison group, no alpha search)

torch.manual_seed(a.seed)
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="cuda:0")
model.seqlen = a.seqlen
model.eval()
tok = AutoTokenizer.from_pretrained(a.model)
n, m = (2, 4) if a.sparsity_type == "2:4" else (0, 0)
t0 = time.time()
if a.method == "wanda":
    prune_wanda(a, model, tok, torch.device("cuda:0"), prune_n=n, prune_m=m)
else:
    prune_sparsegpt(a, model, tok, torch.device("cuda:0"), prune_n=n, prune_m=m, percdamp=0.01, blocksize=128)
prune_s = time.time() - t0
model.to("cuda:0")  # wanda-main get_inps() moves embed_tokens/norm/rotary/layers[0] back to CPU
sp = check_sparsity(model)
print(f"[repro] pruning took {prune_s/60:.1f} min, layer sparsity {sp:.4f}", flush=True)
model.config.use_cache = False
name = "Wanda" if a.method == "wanda" else "SparseGPT"
evaluate(model, tok, a.out, meta={"method": name, "model": a.model, "sparsity": a.sparsity_ratio,
                                  "sparsity_type": a.sparsity_type, "cal": f"c4 {a.nsamples}x{a.seqlen} seed{a.seed}",
                                  "dtype": "bf16", "measured_layer_sparsity": sp, "prune_seconds": prune_s})
