"""Collect results/*/*.json and logs/worker_gpu*.log into results/SUMMARY.md.

Tables: (1) zero-shot accuracy, (2) efficiency of the pruned model (params, MACs, latency, throughput,
memory, speedup vs dense), (3) wall-clock runtime of each reproduction job (pruning vs evaluation).
"""
import datetime as dt
import glob
import json
import os
import re
import sys

R = os.path.dirname(os.path.abspath(__file__))
# `python3 collect_results.py mc` -> results_mc/ (letter-choice prompts from prompt-samples/task_data.py)
MC = len(sys.argv) > 1 and sys.argv[1] == "mc"
RES = "results_mc" if MC else "results"
TASKS = ["boolq", "piqa", "hellaswag", "winogrande", "arc_easy", "arc_challenge", "openbookqa", "siqa"]
ORDER = ["dense", "gisp", "minitron", "slicegpt", "llmpruner", "langprune", "wanda", "sparsegpt", "tom", "swiftsvd", "zerosum", "d2quant", "armor"]
NAMES = {"dense": "Dense", "gisp": "GISP", "minitron": "Minitron", "slicegpt": "SliceGPT",
         "armor": "ARMOR (2:4)", "langprune": "Lang-Prune", "llmpruner": "LLM-Pruner",
         "wanda": "Wanda", "sparsegpt": "SparseGPT", "tom": "TOM-Pruning",
         "swiftsvd": "Swift-SVD", "zerosum": "Zero-Sum SVD", "d2quant": "D²Quant"}
MODELS = ["Qwen3-4B-Base", "Qwen3-8B-Base", "Qwen3-14B-Base"]
MASK_BASED = ("gisp", "armor", "wanda", "sparsegpt", "tom")  # dense shapes kept; zeros only


def load_rows():
    dense = {m: json.load(open(p)) for m in MODELS
             if os.path.exists(p := f"{R}/{RES}/dense/{m}.json")}
    out = []
    for method in ORDER:
        for f in sorted(glob.glob(f"{R}/{RES}/{method}/**/*.json", recursive=True)):
            d = json.load(open(f))
            model = next((m for m in MODELS if m in f), None)
            setting = "2:4" if method == "armor" else d["meta"].get("target_sparsity", d["meta"].get("sparsity", ""))
            if method == "tom":
                st = d["meta"].get("sparsity_type", "unstructured")
                setting = st if st != "unstructured" else f"{setting} unstr."
            if method == "swiftsvd":
                setting = f"ratio {d['meta']['ratio']} kept"
            if method == "zerosum":
                setting = f"{d['meta']['prune_ratio']} pruned"
            if method == "d2quant":
                setting = f"W{d['meta']['bits']} g{d['meta']['group_size']}"
            if method in ("wanda", "sparsegpt"):
                setting = "2:4" if d["meta"].get("sparsity_type") == "2:4" else f"{setting} unstr."
            out.append({"key": method, "method": NAMES[method], "model": model, "setting": setting,
                        "d": d, "dense": dense.get(model)})
    return out


def fmt(x, nd=2, pct=False, unit=""):
    if x is None:
        return "–"
    return f"{100 * x:.1f}" if pct else f"{x:.{nd}f}{unit}"


def accuracy_table(rows):
    lines = ["| Model | Method | Setting | " + " | ".join(TASKS) + " | Avg ↑ |", "|" + "---|" * (4 + len(TASKS))]
    for r in rows:
        zs = r["d"].get("zero_shot", {})
        accs = [zs.get(t, {}).get("acc_norm", zs.get(t, {}).get("acc")) for t in TASKS]
        lines.append(f"| {r['model']} | {r['method']} | {r['setting']} | " +
                     " | ".join(fmt(a, pct=True) for a in accs) + f" | {fmt(zs.get('avg'), pct=True)} |")
    return "\n".join(lines)


def efficiency_table(rows):
    hdr = ("| Model | Method | Setting | Params (B) | Params removed (%) | Linear MACs/token (G) dense / nonzero | "
           "Prefill bs1×512 (ms) | Prefill bs8×512 (tok/s) | Decode bs1 (tok/s) | Speedup prefill / decode | Peak mem (GB) |")
    lines = [hdr, "|" + "---|" * 11]
    for r in rows:
        d, dn = r["d"], r["dense"] or {}
        p, inf = d["params"], d.get("inference", {})
        n = p["nonzero"] if r["key"] in MASK_BASED else p["total"]
        removed = 1 - n / dn["params"]["total"] if dn else None
        macs = d.get("macs_per_token_linear", {})
        dinf = dn.get("inference", {})
        sp_pre = dinf.get("prefill_ms_median") / inf["prefill_ms_median"] if inf.get("prefill_ms_median") and dinf.get("prefill_ms_median") else None
        sp_dec = inf.get("decode_tokens_per_s") / dinf["decode_tokens_per_s"] if inf.get("decode_tokens_per_s") and dinf.get("decode_tokens_per_s") else None
        dec = fmt(inf.get("decode_tokens_per_s"), 1) if "generate_error" not in inf else "error"
        lines.append(
            f"| {r['model']} | {r['method']} | {r['setting']} | {fmt(n / 1e9)} | {fmt(removed, pct=True)} | "
            f"{fmt(macs.get('dense', 0) / 1e9 if macs else None)} / {fmt(macs.get('nonzero', 0) / 1e9 if macs else None)} | "
            f"{fmt(inf.get('prefill_ms_median'), 1)} | {fmt(inf.get('prefill_bs8_tokens_per_s'), 0)} | {dec} | "
            f"{fmt(sp_pre, 2, unit='×')} / {fmt(sp_dec, 2, unit='×')} | {fmt(inf.get('peak_mem_gb'), 1)} |")
    return "\n".join(lines)


def job_runtimes():
    """Parse worker logs -> {job_name: (start, end or None, rc, gpu)}; last run of each job wins."""
    jobs = {}
    pat = re.compile(r"\[(.+?)\] GPU(\d) (start|end) (\S+?)\.sh(?: rc=(\d+))?")
    events = []  # merge both GPUs' logs in time order, so a rerun on the other GPU wins
    for f in sorted(glob.glob(f"{R}/logs/worker_gpu*.log")):
        for line in open(f):
            if m := pat.search(line):
                events.append((dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"), m.group(3) == "start", m))
    for t, _, m in sorted(events, key=lambda x: (x[0], x[1])):  # an end sorts before a start at the same second
        name, gpu = m.group(4), m.group(2)
        if m.group(3) == "start":
            jobs[name] = [t, None, None, gpu]
        elif name in jobs and jobs[name][3] == gpu:
            jobs[name][1], jobs[name][2] = t, int(m.group(5))
    return jobs


def runtime_table(rows):
    evals = {}
    for r in rows:  # eval time per (method, model); GISP has one per sparsity point
        k = (r["key"], r["model"])
        evals[k] = evals.get(k, 0) + r["d"].get("eval_seconds", 0)
    now = dt.datetime.now()
    lines = ["| Job | GPU | Start | End | Status | Wall (h) | of which unified eval (h) | ≈ pruning (h) |",
             "|" + "---|" * 8]
    for name, (s, e, rc, gpu) in sorted(job_runtimes().items(), key=lambda x: x[1][0]):
        if ("_mc_" in name) != MC or "_orig_" in name:
            continue
        m = re.match(r"\d+b?_(?:mc_)?([a-z]+)_(?:siqa_)?(?:(?:unstructured|2-4)_)?(Qwen3-\d+B-Base)", name)
        status = "running" if e is None else ("ok" if rc == 0 else f"failed rc={rc}")
        wall = ((e or now) - s).total_seconds() / 3600
        backfill = "_siqa_" in name or name.startswith("09_") or (m and m.group(1) in ("wanda", "sparsegpt"))  # 2 settings share a key
        ev = evals.get((m.group(1), m.group(2)), 0) / 3600 if m and status != "running" and not backfill else None
        prune = wall - ev if ev is not None and m and m.group(1) != "dense" else None
        lines.append(f"| {name} | {gpu} | {s:%m-%d %H:%M} | {f'{e:%m-%d %H:%M}' if e else '–'} | {status} | "
                     f"{wall:.2f} | {fmt(ev)} | {fmt(prune)} |")
    return "\n".join(lines)


def main():
    rows = load_rows()
    rows.sort(key=lambda r: (MODELS.index(r["model"]) if r["model"] in MODELS else 9, ORDER.index(r["key"])))
    md = "\n\n".join([
        "# Pruning reproduction on Qwen3-Base",
        ("## Zero-shot accuracy, letter-choice prompts (prompt-samples/task_data.py; acc of argmax log P(' X' | prompt), "
         "fp32 lm_head, batch 1)" if MC else "## Zero-shot accuracy (lm-eval 0.4.9, acc_norm where available)"),
        accuracy_table(rows),
        "## Efficiency (bf16, HF transformers, 1× A100 80GB, batch-1 unless noted)",
        "Mask-based methods (GISP, Wanda, SparseGPT, ARMOR 2:4) keep dense weight shapes, so they run at dense speed here; "
        "their savings show only in the nonzero MACs column. Speedups are relative to the dense model of the same size.",
        efficiency_table(rows),
        "## Job runtimes (wall clock, from logs/worker_gpu*.log)",
        "'≈ pruning' = job wall time minus unified-eval time; it includes model loading and calibration-data prep.",
        runtime_table(rows)])
    open(f"{R}/{RES}/SUMMARY.md", "w").write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
