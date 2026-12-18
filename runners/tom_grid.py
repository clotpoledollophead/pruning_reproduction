"""Grid search for TOM-Pruning lambda_m / sigma (no value given in paper or repo).

Selection metric: C4 *validation* perplexity (held-out, not a test set used in our evals), Wanda's protocol
(c4-validation.00000-of-00008, first 1100 docs joined, first 256 x 2048 tokens). Model/sparsity: Qwen3-4B-Base, 70%
unstructured (paper's main setting). Calibration identical to run_tom.py (128 x 4096 C4 train, seed 0).
lambda_m = 0 reduces the TOM score to Wanda's |W|*||X|| (squared), a built-in sanity baseline.
Appends one TSV row per (lambda_m, sigma) to --out; skips pairs already in the file, so it can be resumed or split.
"""
import argparse, csv, os, random, sys, time
import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

R = "/workspace/S115065538/pruning_reproduction"
sys.path.insert(0, f"{R}/TOM/external_code_TOM")
sys.path.insert(0, f"{R}/runners")
from tom_pruning.prune import prune_tom, measured_sparsity  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-4B-Base")
ap.add_argument("--sparsity_ratio", type=float, default=0.7)
ap.add_argument("--grid", required=True, help="comma list of lambda:sigma")
ap.add_argument("--out", default=f"{R}/results/tom_grid/Qwen3-4B-Base_sp0.7.tsv")
a = ap.parse_args()


def sample_c4(tokenizer, nsamples, seqlen, seed):  # same as run_tom.py / repo experiments/calibration.py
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


@torch.no_grad()
def c4_val_ppl(model, tok, seqlen=2048, nblocks=256):
    val = load_dataset("allenai/c4", data_files={"validation": "en/c4-validation.00000-of-00008.json.gz"},
                       split="validation")
    enc = tok(" ".join(val[:1100]["text"]), return_tensors="pt").input_ids[:, :nblocks * seqlen]
    nll = 0.0
    for i in range(nblocks):
        x = enc[:, i * seqlen:(i + 1) * seqlen].to("cuda:0")
        logits = model(x).logits[:, :-1].float()
        nll += torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1)).item()
    return float(np.exp(nll / nblocks))


done = set()
if os.path.exists(a.out):
    with open(a.out) as f:
        done = {(float(r["lambda_m"]), float(r["sigma"])) for r in csv.DictReader(f, delimiter="\t")}
os.makedirs(os.path.dirname(a.out), exist_ok=True)
tok = AutoTokenizer.from_pretrained(a.model)
cal = None
for pair in a.grid.split(","):
    lam, sig = map(float, pair.split(":"))
    if (lam, sig) in done:
        print(f"[grid] skip {lam} {sig}", flush=True)
        continue
    torch.manual_seed(0); np.random.seed(0)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="cuda:0",
                                                 low_cpu_mem_usage=True)
    model.seqlen = min(model.config.max_position_embeddings, 4096)
    model.eval()
    if cal is None:
        cal = sample_c4(tok, 128, model.seqlen, 0)
    t0 = time.time()
    prune_tom(model, cal, "cuda:0", a.sparsity_ratio, lam, sig)
    dt = time.time() - t0
    sp = measured_sparsity(model)
    ppl = c4_val_ppl(model, tok)
    print(f"[grid] lambda_m={lam} sigma={sig} sparsity={sp:.4f} c4val_ppl={ppl:.3f} prune={dt:.0f}s", flush=True)
    new = not os.path.exists(a.out)
    with open(a.out, "a") as f:
        w = csv.writer(f, delimiter="\t")
        if new:
            w.writerow(["lambda_m", "sigma", "sparsity", "c4val_ppl", "prune_s"])
        w.writerow([lam, sig, f"{sp:.4f}", f"{ppl:.4f}", f"{dt:.0f}"])
    del model
    torch.cuda.empty_cache()
