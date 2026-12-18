"""Export every result to CSV.

results/all_results.csv  one row per (eval suite, model, method, setting): 8 task accuracies (%), average,
                         params, MACs, efficiency. eval_suite = lm_eval (results/) or mc_letter (results_mc/).
results/accuracy.csv     own accuracies only (both suites + paper-model checks), with params_removed_pct.
results/orig_checks.csv  paper-model sanity checks (each in its paper's own protocol), one row per metric.
Rerun any time; rows for jobs still running are simply absent.
"""
import csv
import glob
import json
import os

R = os.path.dirname(os.path.abspath(__file__))
TASKS = ["boolq", "piqa", "hellaswag", "winogrande", "arc_easy", "arc_challenge", "openbookqa", "siqa"]
METHODS = {"dense": "Dense", "gisp": "GISP", "minitron": "Minitron", "slicegpt": "SliceGPT", "llmpruner": "LLM-Pruner",
           "langprune": "Lang-Prune", "wanda": "Wanda", "sparsegpt": "SparseGPT", "armor": "ARMOR", "tom": "TOM-Pruning",
           "swiftsvd": "Swift-SVD", "zerosum": "Zero-Sum SVD", "d2quant": "D²Quant"}
MODELS = ["Qwen3-4B-Base", "Qwen3-8B-Base", "Qwen3-14B-Base"]
MINITRON_TARGET = {"Qwen3-4B-Base": "target 3B params", "Qwen3-8B-Base": "target 6B params",
                   "Qwen3-14B-Base": "target 10B params"}  # --prune_target_params in jobs 30_minitron_*
MASK_BASED = ("gisp", "wanda", "sparsegpt", "armor", "tom")  # dense shapes kept: count nonzero params
SUITES = {"lm_eval": ("results", "lm-eval 0.4.9; acc_norm where available else acc"),
          "mc_letter": ("results_mc", "prompt-samples/task_data.py letter-choice; acc")}


def r2(x, k=2):
    return None if x is None else round(x, k)


def dense_params():
    out = {}
    for m in MODELS:
        f = f"{R}/results/dense/{m}.json"
        if os.path.exists(f):
            out[m] = json.load(open(f))["params"]["total"]
    return out


def main_rows():
    dense = dense_params()
    rows = []
    for suite, (root, metric) in SUITES.items():
        for key, name in METHODS.items():
            for f in sorted(glob.glob(f"{R}/{root}/{key}/**/*.json", recursive=True)):
                d = json.load(open(f))
                model = next((m for m in MODELS if m in f), None)
                if model is None or "zero_shot" not in d:
                    continue
                meta = d.get("meta", {})
                if key in ("wanda", "sparsegpt"):
                    setting = "2:4" if "2-4" in f else "50% unstructured"
                elif key == "tom":
                    st = meta.get("sparsity_type", "unstructured")
                    setting = st if st != "unstructured" else f"{round(100 * meta['sparsity'])}% unstructured"
                elif key == "swiftsvd":  # params kept ratio, uniform ranks; params counted factored r*(m+n)
                    setting = f"{round(100 * meta['ratio'])}% params kept (uniform rank)"
                elif key == "zerosum":
                    setting = f"{round(100 * meta['prune_ratio'])}% params pruned"
                elif key == "d2quant":  # weight-only PTQ: no params removed
                    setting = f"W{meta['bits']} group {meta['group_size']} (weight-only)"
                elif key == "armor":
                    setting = "2:4"
                elif key == "minitron":
                    setting = MINITRON_TARGET[model]
                else:
                    setting = meta.get("target_sparsity", meta.get("sparsity", ""))
                zs, inf = d["zero_shot"], d.get("inference", {})
                p, macs = d.get("params", {}), d.get("macs_per_token_linear", {})
                row = {"eval_suite": suite, "metric": metric, "model": model, "method": name,
                       "setting": setting, "measured_sparsity": r2(meta.get("measured_sparsity"), 4)}
                kept = p.get("nonzero" if key in MASK_BASED else "total") if p else None
                row["params_removed_pct"] = (r2(100 * (1 - kept / dense[model]), 1)
                                             if kept and model in dense and key != "dense" else (0.0 if key == "dense" else None))
                for t in TASKS:
                    v = zs.get(t, {})
                    a = v.get("acc_norm", v.get("acc")) if suite == "lm_eval" else v.get("acc")
                    row[t] = r2(None if a is None else 100 * a)
                accs = [row[t] for t in TASKS if row[t] is not None]
                row["avg"] = r2(sum(accs) / len(accs)) if len(accs) == len(TASKS) else None
                row.update({"params_total_B": r2(p.get("total", 0) / 1e9, 3) if p else None,
                            "params_nonzero_B": r2(p.get("nonzero", 0) / 1e9, 3) if p else None,
                            "linear_macs_dense_G": r2(macs.get("dense", 0) / 1e9, 3) if macs else None,
                            "linear_macs_nonzero_G": r2(macs.get("nonzero", 0) / 1e9, 3) if macs else None,
                            "prefill_bs1x512_ms": r2(inf.get("prefill_ms_median")),
                            "prefill_bs8x512_tok_s": r2(inf.get("prefill_bs8_tokens_per_s"), 0),
                            "decode_bs1_tok_s": r2(inf.get("decode_tokens_per_s")),
                            "peak_mem_GB": r2(inf.get("peak_mem_gb")),
                            "eval_seconds": r2(d.get("eval_seconds"), 0), "source": os.path.relpath(f, R)})
                rows.append(row)
    order = lambda r: (list(SUITES).index(r["eval_suite"]), MODELS.index(r["model"]),
                       list(METHODS.values()).index(r["method"]), str(r["setting"]))
    return sorted(rows, key=order)


def orig_rows():
    out = []

    def add(paper_model, method, setting, protocol, metric, value, source):
        out.append({"check": f"{method} / {paper_model}", "method": method, "model": paper_model, "setting": setting,
                    "protocol": protocol, "metric": metric, "value": r2(value, 2), "source": source})

    # SliceGPT OPT-6.7B (PPL) - from the job log
    log = f"{R}/logs/job_40_orig_slicegpt_opt-6.7b.log"
    if os.path.exists(log):
        for line in open(log, errors="ignore").read().replace("\r", "\n").split("\n"):
            if "After rotating and slicing" in line:
                add("OPT-6.7B", "SliceGPT", "25% slicing", "WikiText-2 cal 1024x2048, fp16",
                    "wikitext2_ppl", float(line.split()[-1]), os.path.relpath(log, R))
    # SliceGPT Phi-2 (zero-shot, paper's run_lm_eval.py)
    f = f"{R}/results/orig_raw/outputs/orig/slicegpt_phi-2/lm_eval/0_shot_task_results.json"
    if os.path.exists(f):
        for t, v in json.load(open(f)).items():
            add("Phi-2", "SliceGPT", "25% slicing", "lm-eval 0.4.1, 0-shot (paper script)", f"{t}_acc", 100 * v,
                os.path.relpath(f, R))
    # GISP Llama-3-8B (GISP's own eval) per sparsity point
    for f in sorted(glob.glob(f"{R}/results/orig_raw/GISP/outputs/*Meta-Llama-3-8B*/0_sp_*_lm_eval.json")):
        sp = float(os.path.basename(f).split("_")[2])
        r = json.load(open(f)).get("results", {})
        accs = {}
        for t, v in r.items():
            a = v.get("acc_norm,none", v.get("acc,none"))
            if a is not None:
                accs[t] = 100 * a
                add("Llama-3-8B", "GISP", f"{sp:.3f} sparsity", "GISP repo lm-eval 0.4.2, 0-shot", f"{t}_acc", 100 * a,
                    os.path.relpath(f, R))
        if accs:
            add("Llama-3-8B", "GISP", f"{sp:.3f} sparsity", "GISP repo lm-eval 0.4.2, 0-shot", "avg7_acc",
                sum(accs.values()) / len(accs), os.path.relpath(f, R))
    # Minitron Llama-3.1-8B (unified lm-eval, no KD)
    f = f"{R}/results/orig/minitron_Llama-3.1-8B.json"
    if os.path.exists(f):
        zs = json.load(open(f)).get("zero_shot", {})
        vals = {t: zs[t].get("acc_norm", zs[t]["acc"]) for t in TASKS if t in zs}
        for t, a in vals.items():
            add("Llama-3.1-8B", "Minitron", "target 4.5B, no KD", "unified lm-eval 0.4.9, 0-shot", f"{t}_acc", 100 * a,
                os.path.relpath(f, R))
        if vals:
            add("Llama-3.1-8B", "Minitron", "target 4.5B, no KD", "unified lm-eval 0.4.9, 0-shot", "avg8_acc",
                100 * sum(vals.values()) / len(vals), os.path.relpath(f, R))
    # Lang-Prune Qwen3-8B (mC4 PPL, 25 languages)
    f = f"{R}/results/orig_raw/LangPrune/prune_log/langprune_qwen_sp50_max/ppl_results.json"
    if os.path.exists(f):
        d = json.load(open(f))
        core = ["ar", "iw", "cs", "ru", "de", "en", "es", "id", "zh"]
        for lang, v in d.items():
            add("Qwen3-8B", "Lang-Prune", "50%, max merge", "mC4 validation PPL (scripts/run_qwen.sh)", f"ppl_{lang}", v,
                os.path.relpath(f, R))
        c = [d[l] for l in core if l in d]
        o = [v for l, v in d.items() if l not in core]
        add("Qwen3-8B", "Lang-Prune", "50%, max merge", "mC4 validation PPL", "ppl_avg_core9", sum(c) / len(c), os.path.relpath(f, R))
        add("Qwen3-8B", "Lang-Prune", "50%, max merge", "mC4 validation PPL", "ppl_avg_other16", sum(o) / len(o), os.path.relpath(f, R))
        add("Qwen3-8B", "Lang-Prune", "50%, max merge", "mC4 validation PPL", "ppl_avg_all25", sum(d.values()) / len(d),
            os.path.relpath(f, R))
    return out


def write(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"{os.path.relpath(path, R)}: {len(rows)} rows")


def accuracy_rows(main, orig):
    """Own reproduction accuracies only (no paper numbers, no PPL / efficiency)."""
    rows = [{"group": "Qwen3 reproduction", "eval_suite": r["eval_suite"], "model": r["model"], "method": r["method"],
             "setting": r["setting"], "params_removed_pct": r["params_removed_pct"],
             **{t: r[t] for t in TASKS}, "avg": r["avg"]} for r in main]
    checks = {}
    for x in orig:
        if not x["metric"].endswith("_acc") or x["metric"].startswith("avg"):
            continue
        checks.setdefault((x["model"], x["method"], x["setting"], x["protocol"]), {})[x["metric"][:-4]] = x["value"]
    for (model, method, setting, protocol), v in checks.items():
        if method == "GISP" and setting.startswith("0.507"):
            continue  # trajectory end point, duplicate of the 50% point
        accs = [v[t] for t in TASKS if t in v]
        rows.append({"group": "paper-model check", "eval_suite": protocol, "model": model, "method": method,
                     "setting": setting, "params_removed_pct": None, **{t: v.get(t) for t in TASKS},
                     "avg": r2(sum(accs) / len(accs))})
    return rows


if __name__ == "__main__":
    main, orig = main_rows(), orig_rows()
    write(f"{R}/results/all_results.csv", main)
    write(f"{R}/results/orig_checks.csv", orig)
    write(f"{R}/results/accuracy.csv", accuracy_rows(main, orig))
