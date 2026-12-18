# Pruning reproduction on Qwen3-Base (4B / 8B / 14B)

Re-runs published LLM pruning methods with their official code on Qwen3-4B/8B/14B-Base and evaluates every pruned
model with one shared evaluation (no recovery fine-tuning / KD unless the method itself requires it).

| Method | Venue | Setting (paper default) |
|---|---|---|
| GISP | ACL'26 | 20/30/40/50% global structured |
| SliceGPT | ICLR'24 | 25% slicing |
| Minitron (no KD) | NeurIPS'24 | depth+width to ~3B / 6B / 10B params |
| LLM-Pruner | NeurIPS'23 | 25% block-wise |
| Lang-Prune | COLM'26 | 50% |
| Wanda | ICLR'24 | 50% unstructured, 2:4 |
| SparseGPT | ICML'23 | 50% unstructured, 2:4 |
| TOM-Pruning | NeurIPS'26 | 40/50/60/70% unstructured, 2:4, 4:8 (λm/σ grid-searched, see below) |

Not run / stopped: SNIPER (no public code), ARMOR (stopped), GPTailor, TRSP, IFPruning (dropped).

## Results

- `results/accuracy.csv` – accuracies from our runs only (both eval suites + paper-model sanity checks).
- `results/all_results.csv` – accuracies + params, MACs, prefill/decode speed, peak memory.
- `results/orig_checks.csv` – each method on the paper's own model, to check the reproduction against the paper.
- `results/SUMMARY.md`, `results_mc/SUMMARY.md` – markdown tables per suite.
- Per-run JSONs: `results/<method>/…` (lm-eval suite), `results_mc/<method>/…` (letter-choice suite).
- `results/tom_grid/` – TOM-Pruning λm/σ search (C4-validation PPL, Qwen3-4B, 70%).

## Evaluation (`unified_eval/`)

Two suites over BoolQ, PIQA, HellaSwag, WinoGrande, ARC-e, ARC-c, OpenBookQA, SIQA (zero-shot):

1. `lm_eval` – lm-evaluation-harness 0.4.9, acc_norm where available.
2. `mc_letter` (`UNIFIED_EVAL_PROMPT=mc`) – prompts from `prompt-samples/task_data.py` (question + lettered options +
   `Answer:`), scored by argmax log P(" X" | prompt) with an fp32 LM head, batch 1. Data is rebuilt with
   `unified_eval/build_mc_data.py`. Records the predicted-label distribution per task.

Efficiency (params, nonzero linear MACs/token, bf16 HF prefill/decode speed on one A100 80GB) is measured in the same
call. Mask-based methods keep dense shapes, so they show no speedup there. Prompt details: `prompts_used.md`.

## Layout

- `runners/` – our drivers that call the official code (Wanda/SparseGPT, SliceGPT-Qwen3, TOM, pickled-model eval).
- `jobs/` – every job script that was run (`done/`, `failed/`, `cancelled/`), plus the GPU queue workers
  (`worker2.sh`, `switch_gpu.sh`).
- `envsetup/` – how each Python environment was built.
- `third_party/` – the official repos we used: URL, exact commit, and our patches (`repro.patch`, `added/`).
  Lines we changed are marked `[repro]`. Clone + checkout + apply to rebuild the tree.
- `collect_results.py` (`… mc` for the MC suite) and `export_csv.py` regenerate the summaries and CSVs.

Models, datasets, checkpoints and logs are not in the repo.
