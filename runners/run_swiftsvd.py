"""Swift-SVD (ICML'26) on Qwen3-Base, uniform rank allocation, unified MC eval on the in-memory compressed model.

Official code: github.com/... cloned to compression/Swift-SVD (commit 58f5771). Used as-is:
  * utils.svd.IncrementalSVD (output-side XtX accumulation -> eigh -> V)
  * update_svd_weights_end.apply_full_svd_redemption (W <- V_r V_r^T W, uniform ranks per matrix type)
Calibration follows run_uniform.sh / train_svd.py: C4, 256 samples x 2048 tokens, seed 42, same sampling loop
(join docs with "\\n\\n", random char window of 10*seqlen, tokenize, first seqlen tokens), model in fp16.
Changes (pipeline only, no algorithm change):
  * train_svd.py reads local C4 arrow files; here the same C4 en train shard 00000 is read from the HF hub json.gz.
  * SVD computed once in memory (no pickles: the repo writes ~27-108 GB per model); only V[:, :r_max] is kept.
  * 'key_post_rope' basis is not collected: only used by the KV-cache variant, not by the weight update.
  * the three ratios are applied to a fresh copy of the original weights each time.
Param count: a rank-r matrix (m x n) is counted as factored, r*(m+n) (the paper's compression-ratio definition).
"""
import argparse, copy, gc, json, os, random, sys, time
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

R = "/workspace/S115065538/pruning_reproduction"
sys.path.insert(0, f"{R}/compression/Swift-SVD")
sys.path.insert(0, f"{R}/unified_eval")
from utils.svd import IncrementalSVD  # noqa: E402
from update_svd_weights_end import apply_full_svd_redemption  # noqa: E402
from unified_eval import evaluate  # noqa: E402

torch.set_float32_matmul_precision('high')  # as train_svd.py
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--ratios", default="0.8,0.6,0.4")
ap.add_argument("--nsamples", type=int, default=256)
ap.add_argument("--seqlen", type=int, default=2048)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--batch_layers", type=int, default=8)
ap.add_argument("--dtype", default="float16")
ap.add_argument("--out_dir", default=f"{R}/results_mc/swiftsvd")
a = ap.parse_args()
ratios = [float(x) for x in a.ratios.split(",")]
name = a.model.rstrip("/").split("/")[-1]
todo = [r for r in ratios if not os.path.exists(f"{a.out_dir}/{name}_r{r}.json")]
if not todo:
    print("all done"); sys.exit(0)
dtype = getattr(torch, a.dtype)

tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype, device_map="cuda:0", low_cpu_mem_usage=True)
model.eval()
cfg = model.config
H = cfg.hidden_size
hd = getattr(cfg, "head_dim", H // cfg.num_attention_heads)
qo, kv, I = hd * cfg.num_attention_heads, hd * cfg.num_key_value_heads, cfg.intermediate_size
dims = {"query": qo, "key": kv, "value": kv, "output": H, "gate": I, "up": I, "down": H}  # qwen3: o_proj out = H
in_dims = {"query": H, "key": H, "value": H, "output": qo, "gate": H, "up": H, "down": I}


def rank_of(nm, ratio):  # update_svd_weights_end.py uniform branch
    d = {"query": qo, "output": qo, "key": kv, "value": kv}.get(nm, I)
    return max(1, int(d * H * ratio / (d + H)))


rmax = {nm: rank_of(nm, max(ratios)) for nm in dims}

# ---- calibration data (train_svd.py C4 branch) ----
train = load_dataset("allenai/c4", data_files={"train": "en/c4-train.00000-of-01024.json.gz"}, split="train")
tot = "\n\n".join(train["text"])
random.seed(a.seed)
max_start = max(0, len(tot) - a.seqlen * 10 - 1)
samples = []
for _ in range(a.nsamples):
    i = random.randint(0, max_start)
    samples.append(tok(tot[i:i + a.seqlen * 10], return_tensors="pt").input_ids[:, :a.seqlen])
del tot, train

# ---- incremental SVD, batch_layers layers per pass (train_svd.py) ----
t0 = time.time()
L = cfg.num_hidden_layers
svd_list = [{} for _ in range(L)]
mods = lambda l: {"query": l.self_attn.q_proj, "key": l.self_attn.k_proj, "value": l.self_attn.v_proj,
                  "output": l.self_attn.o_proj, "gate": l.mlp.gate_proj, "up": l.mlp.up_proj, "down": l.mlp.down_proj}
nonfinite = 0
for b0 in range(0, L, a.batch_layers):
    layers = range(b0, min(b0 + a.batch_layers, L))
    inc = {i: {nm: IncrementalSVD(dim=d, device="cuda:0", name=f"{nm}_{i}") for nm, d in dims.items()} for i in layers}
    hooks = [m.register_forward_hook(lambda mod, inp, out, s=inc[i][nm]: s.feed(out.detach()))
             for i in layers for nm, m in mods(model.model.layers[i]).items()]
    with torch.no_grad():
        for x in tqdm(samples, desc=f"layers {layers.start}-{layers.stop-1}"):
            model(input_ids=x.to("cuda:0"), attention_mask=torch.ones_like(x).to("cuda:0"), use_cache=False)
    for h in hooks:
        h.remove()
    for i in layers:
        for nm, s in inc[i].items():
            nonfinite += int(not torch.isfinite(s.XtX).all())
            V, _ = s.finalize()
            svd_list[i][nm] = type("SV", (), {})()
            svd_list[i][nm].V = V[:, :rmax[nm]].contiguous()  # only the columns any ratio uses
    del inc
    gc.collect(); torch.cuda.empty_cache()
svd_s = time.time() - t0
print(f"[repro] SVD calibration {svd_s/60:.1f} min, non-finite XtX: {nonfinite}", flush=True)
assert nonfinite == 0, "fp16 overflow in calibration"

orig = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
dense_total = sum(p.numel() for p in model.parameters())
emb = model.get_input_embeddings().weight.numel()
if not cfg.tie_word_embeddings:
    emb += model.get_output_embeddings().weight.numel()
model.config.use_cache = False
for ratio in todo:
    model.load_state_dict(orig)
    t1 = time.time()
    apply_full_svd_redemption(model, svd_list, ratio=ratio)
    removed = sum(L * (dims[nm] * in_dims[nm] - rank_of(nm, ratio) * (dims[nm] + in_dims[nm])) for nm in dims)
    total = dense_total - removed
    meta = {"method": "Swift-SVD", "model": a.model, "ratio": ratio, "rank_allocation": "uniform",
            "ranks": {nm: rank_of(nm, ratio) for nm in dims}, "cal": f"c4 {a.nsamples}x{a.seqlen} seed{a.seed}",
            "dtype": a.dtype, "svd_seconds": svd_s, "apply_seconds": time.time() - t1,
            "note": "params counted factored r*(m+n); eval runs the dense V_r V_r^T W weights (speed = dense)"}
    os.environ["UNIFIED_EVAL_PROMPT"] = "mc"
    evaluate(model, tok, f"{a.out_dir}/{name}_r{ratio}.json", meta=meta,
             param_override={"total": total, "non_embedding": total - emb, "nonzero": total})
