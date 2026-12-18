"""Unified evaluation shared by every pruning method in this reproduction.

Every method runs in its own venv (dependency pins differ), so each runner
imports this file and calls `evaluate(model, tokenizer, ...)` on the in-memory
pruned model. That keeps the metric code identical across methods regardless
of how each repo stores its pruned checkpoints.

Metrics
  * lm-eval-harness (pinned 0.4.9) zero-shot: boolq piqa hellaswag winogrande
    arc_easy arc_challenge openbookqa siqa  (acc and acc_norm). SIQA uses tasks/social_iqa_pq.yaml
    (upstream social_iqa read from the parquet branch, no dataset script).
  * WikiText-2 perplexity is off by default (skip_ppl=True); the code is kept for reference.
  * parameter counts (total / non-embedding / nonzero)

CLI (for checkpoints that load with AutoModelForCausalLM, e.g. dense baselines):
  python unified_eval.py --model Qwen/Qwen3-8B-Base --out results/dense/Qwen3-8B-Base.json
  add --only_tasks siqa to evaluate just those tasks and merge them into an existing --out json
"""
import argparse
import json
import os
import sys
import time

import torch

TASKS = ["boolq", "piqa", "hellaswag", "winogrande", "arc_easy", "arc_challenge", "openbookqa", "siqa"]
# result key -> lm-eval task name (custom yaml in ./tasks)
TASK_ALIASES = {"siqa": "social_iqa_pq"}
TASK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tasks")
PPL_SEQLEN = 2048


@torch.no_grad()
def wikitext2_ppl(model, tokenizer, seqlen=PPL_SEQLEN, device=None):
    from datasets import load_dataset

    test = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    enc = tokenizer("\n\n".join(test["text"]), return_tensors="pt").input_ids
    n = enc.shape[1] // seqlen
    device = device or _input_device(model)
    nlls = []
    for i in range(n):
        x = enc[:, i * seqlen:(i + 1) * seqlen].to(device)
        logits = model(x).logits.float()
        loss = torch.nn.functional.cross_entropy(
            logits[0, :-1], x[0, 1:].to(logits.device), reduction="sum")
        nlls.append(loss.item())
    return float(torch.exp(torch.tensor(sum(nlls) / (n * (seqlen - 1)))))


def _input_device(model):
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        return next(model.parameters()).device


def param_counts(model):
    total = sum(p.numel() for p in model.parameters())
    nonzero = sum(int((p != 0).sum()) for p in model.parameters())
    emb = 0
    try:
        emb += model.get_input_embeddings().weight.numel()
        out = model.get_output_embeddings()
        if out is not None and out.weight.data_ptr() != model.get_input_embeddings().weight.data_ptr():
            emb += out.weight.numel()
    except Exception:
        pass
    return {"total": total, "non_embedding": total - emb, "nonzero": nonzero}


def lm_eval_zero_shot(model, tokenizer, tasks=TASKS, batch_size="auto", limit=None):
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks import TaskManager

    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size, max_length=PPL_SEQLEN)
    names = [TASK_ALIASES.get(t, t) for t in tasks]
    res = lm_eval.simple_evaluate(model=lm, tasks=names, num_fewshot=0, limit=limit, log_samples=False,
                                  task_manager=TaskManager(include_path=TASK_DIR))
    out = {}
    for t in tasks:
        r = res["results"][TASK_ALIASES.get(t, t)]
        out[t] = {k.split(",")[0]: v for k, v in r.items()
                  if k.split(",")[0] in ("acc", "acc_norm", "acc_stderr", "acc_norm_stderr")}
    out["avg"] = headline_avg(out, tasks)
    return out


# ---- multiple-choice-letter prompts (prompt-samples/task_data.py) ---------------------------------------
# Prompt = task_data.format_example(row, task): question, then one "X: option" line per choice, then "Answer:".
# Score = log P(" " + label | prompt) for each label listed in that prompt ("yes"/"no" for BoolQ); argmax -> acc.
MC_TASKS = {"boolq": "boolq", "piqa": "piqa", "hellaswag": "hellaswag", "winogrande": "winogrande",
            "arc_easy": "arce", "arc_challenge": "arcc", "openbookqa": "obqa", "siqa": "siqa"}
MC_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mc_data")
MC_TOKEN_BUDGET = 1  # 1 -> one prompt per forward, no padding: bf16 results then do not depend on batch shapes


def _mc_examples(task):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "prompt-samples"))
    from task_data import format_example
    exs = []
    for line in open(f"{MC_DATA}/{MC_TASKS[task]}.jsonl"):
        row = json.loads(line)
        prompt, gold = format_example(row, MC_TASKS[task])
        if task == "boolq":
            labels = ["yes", "no"]
        elif "choices" in row:
            labels = [str(l) for l in row["choices"]["label"]]
        else:
            labels = [l for l in "ABCDEFGH" if f"\n{l}: " in prompt]
        assert gold in labels, (task, gold, labels)
        exs.append((prompt, labels, labels.index(gold)))
    return exs


@torch.no_grad()
def mc_zero_shot(model, tokenizer, tasks=TASKS, limit=None):
    device = _input_device(model)
    out = {}
    for task in tasks:
        exs = _mc_examples(task)
        if limit:
            exs = exs[:int(limit) if limit >= 1 else max(1, int(len(exs) * limit))]
        # Label continuations (" A", " yes", ...) are one token, except Qwen splits " 1" -> [" ", "1"]. Tokens shared by
        # all of a question's labels have the same log-prob for every label, so they are appended to the prompt and
        # the labels are compared on the single token where they differ (one forward per prompt; argmax unchanged).
        enc, lab_tok = [], []
        for p, labels, _ in exs:
            conts = [tokenizer(" " + l, add_special_tokens=False).input_ids for l in labels]
            k = len(conts[0]) - 1
            assert all(len(c) == k + 1 and c[:k] == conts[0][:k] for c in conts), (labels, conts)
            enc.append(tokenizer(p, add_special_tokens=False).input_ids + conts[0][:k])
            lab_tok.append([c[k] for c in conts])
        if tokenizer.bos_token_id is not None and getattr(tokenizer, "add_bos_token", False):
            enc = [[tokenizer.bos_token_id] + e for e in enc]
        order = sorted(range(len(exs)), key=lambda i: -len(enc[i]))
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        correct = 0
        pred_dist, gold_dist = {}, {}
        i = 0
        while i < len(order):
            L = len(enc[order[i]])
            bs = max(1, MC_TOKEN_BUDGET // L)
            idx = order[i:i + bs]
            i += bs
            x = torch.full((len(idx), L), pad, dtype=torch.long)
            att = torch.zeros((len(idx), L), dtype=torch.long)
            for r, j in enumerate(idx):  # left padding: last position is the token after "Answer:"
                x[r, L - len(enc[j]):] = torch.tensor(enc[j])
                att[r, L - len(enc[j]):] = 1
            pos = (att.cumsum(-1) - 1).clamp(min=0)
            o = model(input_ids=x.to(device), attention_mask=att.to(device), position_ids=pos.to(device),
                      use_cache=False, output_hidden_states=True)
            hid = o.hidden_states[-1][:, -1]
            head = model.get_output_embeddings()  # fp32 head: bf16 logits often tie between " A" and " B"
            logits = hid.float() @ head.weight.float().T.to(hid.device)
            if getattr(head, "bias", None) is not None:
                logits = logits + head.bias.float()
            # guard: hidden_states[-1] must be the lm_head input (true for HF causal LMs; checked per batch)
            err = (logits - o.logits[:, -1].float()).abs().max().item()
            scale = o.logits[:, -1].float().abs().max().item()
            assert err <= 0.02 * scale + 0.1, f"fp32 head mismatch: {err:.3f} (logit scale {scale:.1f})"
            del o
            logp = torch.log_softmax(logits, -1).cpu()
            for r, j in enumerate(idx):
                scores = [logp[r, t].item() for t in lab_tok[j]]
                pred = max(range(len(scores)), key=scores.__getitem__)
                correct += int(pred == exs[j][2])
                pl = exs[j][1][pred]
                pred_dist[pl] = pred_dist.get(pl, 0) + 1
                gold_dist[exs[j][1][exs[j][2]]] = gold_dist.get(exs[j][1][exs[j][2]], 0) + 1
        # pred_dist vs gold_dist shows collapse onto one letter (diagnostic only; does not affect acc)
        out[task] = {"acc": correct / len(exs), "n": len(exs), "pred_dist": dict(sorted(pred_dist.items())),
                     "gold_dist": dict(sorted(gold_dist.items()))}
        print(f"[unified_eval] mc {task}: {out[task]['acc']:.4f} (n={len(exs)})", flush=True)
    out["avg"] = headline_avg(out, tasks)
    return out


def prompt_style():
    return os.environ.get("UNIFIED_EVAL_PROMPT", "lm_eval")


def headline_avg(zs, tasks=TASKS):
    # acc_norm where the task reports it, else acc (common practice in pruning papers)
    head = [zs[t].get("acc_norm", zs[t]["acc"]) for t in tasks if t in zs]
    return sum(head) / len(head)


INF_PREFILL_LEN = 512
INF_PROMPT_LEN = 128
INF_NEW_TOKENS = 128
INF_REPEATS = 10
INF_BATCH = 8


def linear_macs_per_token(model):
    """Theoretical per-token MACs of all nn.Linear layers (incl. lm_head), excluding the attention score
    matmuls (sequence-length dependent). `dense` uses the stored weight shapes (what actually runs);
    `nonzero` counts only nonzero weights (what mask-based / 2:4 methods could save with sparse kernels)."""
    dense = nonzero = 0
    for m in model.modules():
        if isinstance(m, torch.nn.Linear):
            dense += m.weight.numel()
            nonzero += int((m.weight != 0).sum())
    return {"dense": dense, "nonzero": nonzero}


@torch.no_grad()
def measure_inference(model, tokenizer):
    """Batch-1 latency on the model exactly as each method leaves it (bf16, one A100).
    Note: mask-based methods (GISP zeroed heads/channels, ARMOR 2:4 materialized as dense) keep the dense
    shapes, so no speedup is expected from them here."""
    device = _input_device(model)
    out = {"device": torch.cuda.get_device_name(device), "dtype": str(next(model.parameters()).dtype),
           "prefill_len": INF_PREFILL_LEN, "prompt_len": INF_PROMPT_LEN, "new_tokens": INF_NEW_TOKENS}
    g = torch.Generator().manual_seed(0)
    vocab = min(tokenizer.vocab_size, model.get_input_embeddings().weight.shape[0])
    ids = torch.randint(100, vocab - 100, (1, INF_PREFILL_LEN), generator=g).to(device)

    def timed(fn):
        torch.cuda.synchronize(device)
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize(device)
        return time.perf_counter() - t

    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(3):  # warmup
        model(ids, use_cache=False)
    pre = sorted(timed(lambda: model(ids, use_cache=False)) for _ in range(INF_REPEATS))
    out["prefill_ms_median"] = 1000 * pre[len(pre) // 2]
    out["prefill_tokens_per_s"] = INF_PREFILL_LEN / pre[len(pre) // 2]
    # batched prefill throughput (batch 8 x 512)
    ids8 = ids.repeat(INF_BATCH, 1)
    model(ids8, use_cache=False)
    pre8 = sorted(timed(lambda: model(ids8, use_cache=False)) for _ in range(5))
    out["prefill_bs8_tokens_per_s"] = INF_BATCH * INF_PREFILL_LEN / pre8[2]

    prompt = ids[:, :INF_PROMPT_LEN]
    gen_kwargs = dict(attention_mask=torch.ones_like(prompt), max_new_tokens=INF_NEW_TOKENS, min_new_tokens=INF_NEW_TOKENS, do_sample=False,
                      use_cache=True, pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
    try:
        model.generate(prompt, attention_mask=torch.ones_like(prompt), max_new_tokens=8, min_new_tokens=8, do_sample=False, use_cache=True,
                       pad_token_id=gen_kwargs["pad_token_id"])  # warmup
        dec = sorted(timed(lambda: model.generate(prompt, **gen_kwargs)) for _ in range(3))
        out["generate_s_median"] = dec[1]
        out["decode_tokens_per_s"] = INF_NEW_TOKENS / dec[1]
    except Exception as e:  # some pruned architectures may not support KV-cache generation
        out["generate_error"] = f"{type(e).__name__}: {str(e)[:300]}"
    out["peak_mem_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
    return out


def evaluate(model, tokenizer, out_json, meta=None, tasks=TASKS, batch_size="auto",
             skip_ppl=True, skip_lm_eval=False, limit=None, param_override=None):
    if limit is None and os.environ.get("UNIFIED_EVAL_LIMIT"):  # smoke tests only
        limit = float(os.environ["UNIFIED_EVAL_LIMIT"])
    model.eval()
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    result = {"meta": meta or {}, "params": param_override or param_counts(model),
              "macs_per_token_linear": linear_macs_per_token(model),
              "eval_config": {"ppl_seqlen": PPL_SEQLEN, "tasks": tasks, "num_fewshot": 0,
                              "lm_eval_version": _lm_eval_version()}}
    t0 = time.time()
    result["inference"] = measure_inference(model, tokenizer)
    print(f"[unified_eval] inference: {result['inference']}", flush=True)
    _dump(result, out_json)
    if not skip_ppl:
        result["wikitext2_ppl"] = wikitext2_ppl(model, tokenizer)
        print(f"[unified_eval] wikitext2 ppl = {result['wikitext2_ppl']:.3f}", flush=True)
        _dump(result, out_json)
    result["eval_config"]["prompt_style"] = prompt_style()
    if not skip_lm_eval and prompt_style() == "mc":
        result["eval_config"]["prompt_source"] = "prompt-samples/task_data.py format_example; letter loglikelihood"
        result["zero_shot"] = mc_zero_shot(model, tokenizer, tasks, limit)
        print(f"[unified_eval] zero-shot avg = {result['zero_shot']['avg']:.4f}", flush=True)
    elif not skip_lm_eval:
        result["zero_shot"] = lm_eval_zero_shot(model, tokenizer, tasks, batch_size, limit)
        print(f"[unified_eval] zero-shot avg = {result['zero_shot']['avg']:.4f}", flush=True)
    result["eval_seconds"] = time.time() - t0
    _dump(result, out_json)
    return result


def evaluate_extra_tasks(model, tokenizer, out_json, tasks, batch_size="auto", add_inference=False):
    """Backfill: run only `tasks` and merge them into an existing result json (zero_shot + avg)."""
    model.eval()
    result = json.load(open(out_json))
    if add_inference:
        result["inference"] = measure_inference(model, tokenizer)
        result["macs_per_token_linear"] = linear_macs_per_token(model)
        _dump(result, out_json)
    if not tasks:
        return result
    new = lm_eval_zero_shot(model, tokenizer, tasks, batch_size)
    new.pop("avg")
    zs = result.setdefault("zero_shot", {})
    zs.update(new)
    zs.pop("avg", None)
    zs["avg"] = headline_avg(zs)
    result["eval_config"]["tasks"] = [t for t in TASKS if t in zs]
    _dump(result, out_json)
    print(f"[unified_eval] merged {tasks} into {out_json}; avg = {zs['avg']:.4f}", flush=True)
    return result


def _lm_eval_version():
    try:
        from importlib.metadata import version
        return version("lm_eval")
    except Exception:
        return "unknown"


def _dump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", default="dense")
    ap.add_argument("--batch_size", default="auto")
    ap.add_argument("--limit", type=float, default=None)
    ap.add_argument("--only_tasks", nargs="*", default=None)
    ap.add_argument("--add_inference", action="store_true", help="with --only_tasks: also (re)measure inference")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="cuda")
    if a.only_tasks is not None:
        evaluate_extra_tasks(model, tok, a.out, a.only_tasks, a.batch_size, a.add_inference)
        return
    evaluate(model, tok, a.out, meta={"method": a.method, "model": a.model},
             batch_size=a.batch_size, limit=a.limit)


if __name__ == "__main__":
    sys.exit(main())
