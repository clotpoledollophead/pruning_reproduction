"""TOM-Pruning (NeurIPS'26) on Qwen3, then unified eval on the in-memory pruned model.

Pruning code: official repo github.com/hjc1002/TOM (commit 4aaf8af), cloned to TOM/external_code_TOM; its
tom_pruning.prune.prune_tom / tom_pruning.score.tom_score are used as-is except 3 [repro] patches:
Qwen3 attention_type in the Catcher, batch dim in the stats pass, optional N:M masks.
Repo defaults: 128 C4 calibration sequences x 4096 tokens (C4 en train shard 00000, same sampling loop as the repo),
seed 0, unstructured or N:M 2:4 / 4:8 (paper Sec. 5.1),
layer-wise uniform sparsity, no weight update. lambda_m and sigma: no value in paper or repo -> chosen by grid
search on Qwen3-4B, 70%, C4-validation PPL (runners/tom_grid.py), then fixed for all models/settings.
Changes for Qwen3 (all outside the official package):
  * repo's load_llama() is hard-wired to a local Llama-3.2-1B, so the model is loaded here; bf16 instead of fp16
    because Qwen3 activations overflow fp16 (same choice as our Wanda/SparseGPT runs).
  * repo reads C4 / WikiText-2 from local /data paths, so C4 is read from the HF hub file of the same shard.
Both eval suites are run on the same pruned weights: lm-eval (results/) and letter-choice MC (results_mc/).
"""
import argparse, os, random, sys, time
import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

R = "/workspace/S115065538/pruning_reproduction"
sys.path.insert(0, f"{R}/TOM/external_code_TOM")
sys.path.insert(0, f"{R}/unified_eval")
from tom_pruning.prune import prune_tom, measured_sparsity  # noqa: E402
from unified_eval import evaluate  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--sparsity_ratio", type=float, default=0.7)  # repo default (run.py SPARSITY)
ap.add_argument("--sparsity_type", choices=["unstructured", "2:4", "4:8"], default="unstructured")
ap.add_argument("--lambda_m", type=float, required=True)
ap.add_argument("--sigma", type=float, required=True)
ap.add_argument("--nsamples", type=int, default=128)
ap.add_argument("--seqlen", type=int, default=4096)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out_lmeval", default=None)
ap.add_argument("--out_mc", default=None)
a = ap.parse_args()


def sample_c4(tokenizer, nsamples, seqlen, seed):
    # identical loop to TOM/external_code_TOM/experiments/calibration.py, data from the hub copy of the same shard
    train = load_dataset("allenai/c4", data_files={"train": "en/c4-train.00000-of-01024.json.gz"}, split="train")
    random.seed(seed)
    samples = []
    for _ in range(nsamples):
        while True:
            index = random.randint(0, len(train) - 1)
            tokens = tokenizer(train[index]["text"], return_tensors="pt").input_ids
            if tokens.shape[1] > seqlen:
                break
        start = random.randint(0, tokens.shape[1] - seqlen - 1)
        samples.append(tokens[:, start:start + seqlen])
    return samples


np.random.seed(a.seed)
torch.random.manual_seed(a.seed)
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="cuda:0",
                                             low_cpu_mem_usage=True)
model.seqlen = min(model.config.max_position_embeddings, a.seqlen)
model.eval()
tok = AutoTokenizer.from_pretrained(a.model)
cal = sample_c4(tok, a.nsamples, model.seqlen, a.seed)
t0 = time.time()
n, m = (0, 0) if a.sparsity_type == "unstructured" else map(int, a.sparsity_type.split(":"))
if n:
    a.sparsity_ratio = n / m
prune_tom(model, cal, "cuda:0", a.sparsity_ratio, a.lambda_m, a.sigma, prune_n=n, prune_m=m)
prune_s = time.time() - t0
del cal
torch.cuda.empty_cache()
sp = measured_sparsity(model)
print(f"[repro] pruning took {prune_s/60:.1f} min, layer sparsity {sp:.4f}", flush=True)
model.config.use_cache = False
meta = {"method": "TOM-Pruning", "model": a.model, "sparsity": a.sparsity_ratio, "sparsity_type": a.sparsity_type,
        "lambda_m": a.lambda_m, "sigma": a.sigma, "cal": f"c4 {a.nsamples}x{model.seqlen} seed{a.seed}",
        "dtype": "bf16", "measured_layer_sparsity": sp, "prune_seconds": prune_s}
if a.out_mc:
    os.environ["UNIFIED_EVAL_PROMPT"] = "mc"
    evaluate(model, tok, a.out_mc, meta=dict(meta))
if a.out_lmeval:
    os.environ.pop("UNIFIED_EVAL_PROMPT", None)
    evaluate(model, tok, a.out_lmeval, meta=dict(meta))
