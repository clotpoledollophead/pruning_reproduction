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

## How to reproduce

Everything was run on Linux with NVIDIA A100 80GB GPUs, one GPU per job. The 14B jobs need the full 80 GB. Models
and datasets download from the Hugging Face Hub on first use. The Qwen3-Base models are public; the paper-model checks
also need access to the gated Meta Llama repos (`huggingface-cli login`).

### 1. Get the code

```bash
git clone https://github.com/clotpoledollophead/pruning_reproduction
cd pruning_reproduction
bash third_party/restore.sh                     # clone each official repo at our commit, apply our [repro] changes
bash relocate.sh "$(pwd)" /path/to/hf_home      # rewrite the original machine's absolute paths
```

`relocate.sh` rewrites the project root (`/workspace/S115065538/pruning_reproduction`) and the Hugging Face cache
(`/workspace/models`) in the job scripts, runners and restored upstream configs. Virtualenvs are referenced as
`~/venvs/<name>` everywhere and need no change.

### 2. Build the environments

The scripts use [uv](https://github.com/astral-sh/uv). Set `UV=` in `envsetup/common.sh` to your `uv` binary, then:

```bash
bash envsetup/slicegpt.sh        # ~/venvs/prune_slicegpt  : SliceGPT, Wanda, SparseGPT, TOM, Minitron eval
bash envsetup/gisp.sh            # ~/venvs/prune_gisp      : GISP
bash envsetup/langprune.sh       # ~/venvs/prune_langprune : Lang-Prune, LLM-Pruner, dense baseline
bash envsetup/minitron.sh && bash envsetup/minitron_fix.sh   # ~/venvs/prune_minitron : Minitron pruning (Megatron)
bash envsetup/slicegpt_orig.sh   # ~/venvs/prune_slicegpt_orig : SliceGPT paper-model checks (repo-pinned versions)
```

The exact package versions we ended up with are in `envsetup/freeze/<env>.txt`. To match them exactly instead:
`uv venv -p <python> ~/venvs/<env> && VIRTUAL_ENV=~/venvs/<env> uv pip install -r envsetup/freeze/<env>.txt`.
The Python versions are 3.12 (prune_slicegpt, prune_minitron), 3.10 (prune_gisp, prune_langprune) and 3.11
(prune_slicegpt_orig).

### 3. Build the letter-choice eval data

```bash
~/venvs/prune_langprune/bin/python unified_eval/build_mc_data.py   # writes unified_eval/mc_data/*.jsonl
```

### 4. Run the jobs

Every job that produced a result is in `jobs/done/` (`failed/` and `cancelled/` are history only). A job script is
self-contained. Run one directly:

```bash
CUDA_VISIBLE_DEVICES=0 HF_HOME=/path/to/hf_home bash jobs/done/21_wanda_unstructured_Qwen3-8B-Base.sh
```

Or use the queue: copy the scripts you want into `jobs/pending/` and start one worker per GPU. Each worker takes
the lowest-numbered pending job.

```bash
mkdir -p logs && cp jobs/done/*.sh jobs/pending/
nohup bash jobs/worker2.sh 0 >> logs/worker_gpu0.log 2>&1 &
nohup bash jobs/worker2.sh 1 >> logs/worker_gpu1.log 2>&1 &
```

Each job writes `logs/job_<name>.log`. Stop a worker with `touch jobs/STOP_gpu<id>`, or all workers with
`touch jobs/STOP`.

| Jobs | What they do | Results |
|---|---|---|
| `00_dense_*`, `00b_dense_siqa_*` | dense baselines (lm-eval suite) | `results/dense/` |
| `02_gisp_*`, `15_gisp_*` | GISP prune + eval at 20/30/40/50% | `results/gisp/` |
| `05_slicegpt_*` | SliceGPT 25% | `results/slicegpt/` |
| `10_langprune_*` (`09_*` backfills 14B speed) | Lang-Prune 50% | `results/langprune/` |
| `21_wanda_*`, `21_sparsegpt_*` | Wanda / SparseGPT, 50% unstructured and 2:4 | `results/wanda/`, `results/sparsegpt/` |
| `22_llmpruner_*` | LLM-Pruner 25% | `results/llmpruner/` |
| `30_minitron_*` | Minitron to 3B / 6B / 10B params, no KD | `results/minitron/` |
| `40`–`45_orig_*` | each method on its paper's own model (sanity checks) | `results/orig/`, `results/orig_checks.csv` |
| `50`–`58_mc_*` | the same methods, letter-choice suite | `results_mc/<method>/` |
| `60_tom_grid_*` → `61_tom_*` | TOM-Pruning λm/σ search, then 6 settings × 3 models (letter-choice suite only) | `results/tom_grid/`, `results_mc/tom/` |

Order constraints:

- `55_mc_langprune`, `56_mc_llmpruner` and `57_mc_minitron` only evaluate the checkpoints saved by `10_langprune`,
  `22_llmpruner` and `30_minitron`. Those checkpoints are not in the repo, so run the pruning jobs first. The other
  `5x_mc` jobs prune again from scratch.
- `61_tom_*` waits until the grid search (`60_tom_grid_a` and `60_tom_grid_b`, 25 points) is complete, then uses the
  best λm/σ (`runners/tom_best.py`).

Measured runtimes per job on one A100 80GB, prune + eval (4B / 8B / 14B):

| Method | 4B | 8B | 14B |
|---|---|---|---|
| Wanda | 8 min | 13 min | 20 min |
| SparseGPT | 14 min | 21 min | 36 min |
| TOM-Pruning | 19 min | 24 min | 36 min |
| LLM-Pruner | 7 min | 11 min | 17 min |
| Lang-Prune | 10 min | 13 min | 21 min |
| SliceGPT | 45 min | 1.3 h | 1.9 h |
| Minitron | 41 min | 56 min | 1.4 h |
| GISP (4 sparsity points) | 5.2 h | 7.0 h | 25.9 h |

Each TOM grid point takes about 7 min.

### 5. Collect the results

```bash
python3 collect_results.py        # results/SUMMARY.md     (lm-eval suite)
python3 collect_results.py mc     # results_mc/SUMMARY.md  (letter-choice suite)
python3 export_csv.py             # results/accuracy.csv, all_results.csv, orig_checks.csv
```

Expect small numeric differences from our CSVs: models run in bf16, and GPU kernels are not bit-deterministic.
