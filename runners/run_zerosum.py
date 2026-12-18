"""Zero-Sum SVD (ICML'26) on Qwen3-Base, then unified MC eval of the compressed model.

Official code: compression/Zero-Sum-SVD (commit 37e73f6). Compression = scripts/run_multistage.sh unchanged
(6 outer stages, zero_sum selection, pull-subspace correction, keep_rank_ratio 0.3 at 0.6 else 0, no remap, no
8-bit; repo defaults WikiText-2 256 x 2048, seed 3, fp16), except:
  * [repro] utils/model_utils.get_layers also accepts "qwen" model names (LLaMA layout); the only change that touches compression code.
  * --eval_ppl / --eval_ppl_per_outer_stage / --save_after_truncation dropped (evaluation / per-stage
    checkpoints only; they do not change the compressed weights).
  * [repro] the per-stage PPL evals (always on with --pull_subspace) use --final_eval_datasets (= wikitext2)
    instead of a hard-coded wikitext2+c4+ptb list: C4/PTB need local files the repo does not ship. Eval only.
The repo saves the final model (LowRankLinear factors, fp16) as a torch pickle; it is loaded here, evaluated with
the unified MC suite, then deleted. Params are the real factored parameter count of the saved model.
"""
import argparse, glob, os, shutil, subprocess, sys, time
import torch

R = "/workspace/S115065538/pruning_reproduction"
Z = f"{R}/compression/Zero-Sum-SVD"
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--ratio", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--work", default=f"{R}/outputs/zerosum")
ap.add_argument("--extra", default="", help="extra args for main_zero_sum.py (smoke tests)")
a = ap.parse_args()
work = f"{os.path.abspath(a.work)}/{a.model.split('/')[-1]}_r{a.ratio}"
os.makedirs(work, exist_ok=True)
keep = "0.3" if a.ratio == "0.6" else "0."
cmd = [sys.executable, "main_zero_sum.py", "--model", a.model, "--save_path", work,
       "--global_prune_ratio", a.ratio, "--keep_rank_ratio", keep,
       "--num_stages", "6", "--nsamples_gradient_subset", "1",
       "--selection_mode", "zero_sum", "--importance_seq_len", "2048",
       "--sub_with_teacher_module",
       "--pull_subspace", "--nsamples_subspace_proj", "1", "--subspace_proj_seq_len", "1024",
       "--random_samples_for_pullsubspace", "--final_eval_datasets", "wikitext2"] + a.extra.split()
print("[repro]", " ".join(cmd), flush=True)
t0 = time.time()
if not glob.glob(f"{work}/*/final_*_compressed.pt"):
    # keep only the final state of each \r-updated progress line (repo tqdm bars ignore mininterval)
    pr = subprocess.Popen(cmd, cwd=Z, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)  # binary: keep \r
    for line in pr.stdout:
        print(line.decode(errors="replace").rstrip("\n").split("\r")[-1], flush=True)
    if pr.wait():
        sys.exit(f"main_zero_sum.py failed ({pr.returncode})")
comp_s = time.time() - t0
ckpt = sorted(glob.glob(f"{work}/*/final_*_compressed.pt"))[-1]
summ = sorted(glob.glob(f"{os.path.dirname(ckpt)}/final_summary_*.json"))
sys.path.insert(0, Z)
sys.path.insert(0, f"{R}/unified_eval")
blob = torch.load(ckpt, weights_only=False, map_location="cpu")
model, tok = blob["model"].to("cuda:0").eval(), blob["tokenizer"]
# an unpickled model skips PreTrainedModel.__init__, which registers the output-recording hooks (transformers
# 4.57 modeling_utils.py:2101); without this, output_hidden_states=True returns None. Eval-side only.
from transformers.utils.generic import _CAN_RECORD_REGISTRY  # noqa: E402
for mod in model.modules():
    if getattr(mod, "_can_record_outputs", None):
        _CAN_RECORD_REGISTRY[str(mod.__class__)] = mod._can_record_outputs
from unified_eval import evaluate  # noqa: E402
import json  # noqa: E402
s = json.load(open(summ[-1])) if summ else {}
meta = {"method": "Zero-Sum SVD", "model": a.model, "prune_ratio": float(a.ratio), "keep_rank_ratio": float(keep),
        "num_stages": 6, "cal": f"{s.get('dataset')} {s.get('nsamples')}x{s.get('model_seq_len')} seed{s.get('seed')}",
        "achieved_prune_ratio": s.get("achieved_prune_ratio"), "dtype": str(next(model.parameters()).dtype),
        "compress_seconds": comp_s, "extra": a.extra}
model.config.use_cache = False
os.environ["UNIFIED_EVAL_PROMPT"] = "mc"
evaluate(model, tok, a.out, meta=meta)
shutil.rmtree(work)  # no checkpoints kept
