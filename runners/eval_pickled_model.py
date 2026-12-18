"""Run unified eval on a model saved as a whole pickled module (torch.save({'model': m, 'tokenizer': t}))."""
import argparse, sys, torch
sys.path.insert(0, "/workspace/S115065538/pruning_reproduction/unified_eval")
from unified_eval import evaluate, evaluate_extra_tasks

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--method", required=True); ap.add_argument("--model", required=True)
ap.add_argument("--repo_path", default=None, help="sys.path entry so pickled classes resolve")
ap.add_argument("--sparsity", type=float, default=None)
ap.add_argument("--add_inference_only", action="store_true", help="only (re)measure efficiency, merge into --out")
a = ap.parse_args()
if a.repo_path: sys.path.insert(0, a.repo_path)
d = torch.load(a.ckpt, map_location="cpu", weights_only=False)
model, tok = d["model"].to(torch.bfloat16).cuda(), d["tokenizer"]
model.config.use_cache = False
if a.add_inference_only:
    evaluate_extra_tasks(model, tok, a.out, [], add_inference=True)
else:
    evaluate(model, tok, a.out, meta={"method": a.method, "model": a.model, "ckpt": a.ckpt, "sparsity": a.sparsity})
