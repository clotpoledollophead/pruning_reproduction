# Pruning and compression reproduction on Qwen3-Base (4B / 8B / 14B)

We re-ran published LLM pruning and compression methods with their official code on Qwen3-4B-Base, Qwen3-8B-Base
and Qwen3-14B-Base, and scored every compressed model with one shared evaluation. This file records what we ran,
with which settings and code changes, what we checked against the papers, and how to rerun everything.

Contents: [Status](#status) · [Results](#results) · [Common protocol](#common-protocol) ·
[Per-method details](#per-method-details) · [Sanity checks against the papers](#sanity-checks-against-the-papers) ·
[Methods not run](#methods-not-run) · [Project history](#project-history) · [Layout](#layout) ·
[How to reproduce](#how-to-reproduce) · [Known caveats](#known-caveats)

## Status

| Method | Venue | Type | Settings we ran | Status |
|---|---|---|---|---|
| GISP | ACL'26 | structured pruning | 20 / 30 / 40 / 50% params | done |
| SliceGPT | ICLR'24 | structured (slicing) | 25% slicing | done |
| Minitron (no KD) | NeurIPS'24 | structured (depth + width) | target 3B / 6B / 10B params | done |
| LLM-Pruner | NeurIPS'23 | structured | 25% block-wise | done |
| Lang-Prune | COLM'26 | structured | 50% | done |
| Wanda | ICLR'24 | unstructured / semi-structured | 50% unstructured, 2:4 | done |
| SparseGPT | ICML'23 | unstructured / semi-structured | 50% unstructured, 2:4 | done |
| TOM-Pruning | NeurIPS'26 | unstructured / semi-structured | 40 / 50 / 60 / 70% unstructured, 2:4, 4:8 | done |
| Swift-SVD | ICML'26 | low-rank (SVD) | 80 / 60 / 40% params kept | done |
| D²Quant | NeurIPS'26 | weight-only PTQ | W2 and W3, group 128 | 3 of 6 done (4B W2, 8B W2, 8B W3); rest queued |
| Zero-Sum SVD | ICML'26 | low-rank (SVD) | 20 / 40 / 60% params pruned | queued (0 of 9) |

The queue was paused on 2026-12-18 at 15:45, at the user's request. Still waiting in `jobs/pending/`: D²Quant 4B W3,
14B W2 and 14B W3, and all 9 Zero-Sum SVD jobs.

## Results

### Letter-choice (MC) suite, 8-task average accuracy (%)

This is the main suite (see [Evaluation](#evaluation)). "Removed" is the share of all parameters removed, embeddings
included. For mask-based methods it counts zeroed weights. For low-rank methods it counts the factored size r·(m+n).

| Method | Setting | 4B avg | 4B removed | 8B avg | 8B removed | 14B avg | 14B removed |
|---|---|---|---|---|---|---|---|
| Dense | – | 76.9 | 0 | 80.6 | 0 | 84.4 | 0 |
| GISP | 20% | 61.1 | 17.9 | 61.9 | 17.2 | 68.5 | 17.9 |
| GISP | 30% | 50.4 | 27.2 | 51.9 | 25.3 | 58.7 | 27.0 |
| GISP | 40% | 40.2 | 36.0 | 46.7 | 33.9 | 52.2 | 35.8 |
| GISP | 50% | 36.9 | 45.3 | 39.6 | 42.4 | 44.6 | 44.7 |
| SliceGPT | 25% slicing | 36.9 | 8.6 | 36.9 | 14.6 | 39.7 | 15.5 |
| Minitron (no KD) | 3B / 6B / 10B target | 55.3 | 25.7 | 56.5 | 26.9 | 55.6 | 32.3 |
| LLM-Pruner | 25% | 64.7 | 13.9 | 68.6 | 13.8 | 72.4 | 15.4 |
| Lang-Prune | 50% | 35.7 | 33.4 | 36.7 | 33.2 | 36.9 | 36.2 |
| Wanda | 50% unstructured | 67.3 | 45.2 | 71.8 | 42.4 | 76.3 | 44.7 |
| Wanda | 2:4 | 47.6 | 45.2 | 63.3 | 42.4 | 65.8 | 44.7 |
| SparseGPT | 50% unstructured | 66.6 | 45.2 | 73.3 | 42.4 | 77.6 | 44.7 |
| SparseGPT | 2:4 | 54.2 | 45.2 | 59.4 | 42.4 | 65.5 | 44.7 |
| TOM-Pruning | 40% unstructured | 72.0 | 36.1 | 77.9 | 33.9 | 80.5 | 35.8 |
| TOM-Pruning | 50% unstructured | 67.3 | 45.2 | 73.3 | 42.4 | 76.0 | 44.7 |
| TOM-Pruning | 60% unstructured | 55.9 | 54.2 | 62.0 | 50.9 | 68.5 | 53.7 |
| TOM-Pruning | 70% unstructured | 36.7 | 63.2 | 40.6 | 59.4 | 45.1 | 62.6 |
| TOM-Pruning | 4:8 | 55.7 | 45.2 | 67.7 | 42.4 | 72.1 | 44.7 |
| TOM-Pruning | 2:4 | 48.2 | 45.2 | 61.4 | 42.4 | 65.5 | 44.7 |
| Swift-SVD | 80% kept | 44.4 | 18.1 | 51.6 | 17.0 | 63.7 | 17.9 |
| Swift-SVD | 60% kept | 36.4 | 36.1 | 36.9 | 33.9 | 39.7 | 35.8 |
| Swift-SVD | 40% kept | 33.8 | 54.2 | 34.9 | 50.9 | 36.5 | 53.7 |
| D²Quant | W2 g128 | 44.3 | 0 (2-bit) | 57.0 | 0 (2-bit) | queued | |
| D²Quant | W3 g128 | queued | | 74.3 | 0 (3-bit) | queued | |
| Zero-Sum SVD | 20 / 40 / 60% | queued | | queued | | queued | |

Scores near 25–37 are chance level for this task mix. SliceGPT and Lang-Prune reach that level because they answer
"A" / "yes" almost every time; the predicted-label distribution in each result JSON shows this.

Per-task numbers, the older lm-eval suite and efficiency numbers are in the files below.

### Result files

- `results/accuracy.csv` – every accuracy from our runs, both suites, per task.
- `results/all_results.csv` – accuracies plus params, MACs, prefill / decode speed and peak memory.
- `results/orig_checks.csv` – each method on its paper's own model (see [Sanity checks](#sanity-checks-against-the-papers)).
- `results_mc/SUMMARY.md`, `results/SUMMARY.md` – markdown tables for the MC and lm-eval suites, including runtimes.
- `results_mc/<method>/*.json`, `results/<method>/*.json` – one JSON per run: run metadata (settings, calibration,
  dtype, timings), params, MACs, speed, per-task accuracy, and for MC the predicted-label distribution.
- `results/tom_grid/Qwen3-4B-Base_sp0.7.tsv` – TOM-Pruning λm / σ search.
- `results/orig_raw/` – small raw outputs of the sanity checks (the full outputs were deleted).

## Common protocol

### Models and hardware

- Models: `Qwen/Qwen3-4B-Base`, `Qwen/Qwen3-8B-Base` and `Qwen/Qwen3-14B-Base` from the Hugging Face Hub (base
  models, not instruct).
- Hardware: one NVIDIA A100 80GB per job. Until 2026-12-18 00:00 the jobs ran on GPUs 0 and 1, and after that on GPU 3.
- Python environments: one uv virtualenv per method group under `~/venvs/` (see `envsetup/`), because the
  repos pin incompatible versions.

### Choices that apply to every method

- **Settings:** each paper's default settings, taken from the paper or the official run scripts. Where the paper
  leaves a value open, the per-method section says what we chose.
- **No recovery training:** no fine-tuning, LoRA or knowledge distillation after pruning, even where the paper
  reports numbers after it (Minitron, LLM-Pruner). The user decided this.
- **Official code only:** we call the official implementation and change it only where it fails on Qwen3 or
  on current libraries. Every changed line is marked `[repro]`, and every change is saved in
  `third_party/<repo>/repro.patch`.
- **dtype:** bf16 by default, because Qwen3 activations overflow fp16 in several repos. Exceptions:
  - Swift-SVD and Zero-Sum SVD run in fp16 as their repos do. We checked Swift-SVD's calibration for non-finite
    values; none occurred.
  - D²Quant loads with `dtype="auto"`, which is bf16 for Qwen3.
- **In-memory evaluation:** where possible, the pruned model is evaluated in the same process that pruned it, so no
  checkpoint is written. Methods whose repos save a whole pickled model (Lang-Prune, LLM-Pruner, Zero-Sum SVD) are
  loaded back from that file and evaluated.
- **Checkpoints:** all pruned checkpoints were deleted on 2026-12-18 to free disk. Rerunning an evaluation
  means pruning again.

### Evaluation

All runs call `unified_eval.evaluate(model, tokenizer, out_json, ...)` from `unified_eval/unified_eval.py`. The tasks
are BoolQ, PIQA, HellaSwag, WinoGrande, ARC-Easy, ARC-Challenge, OpenBookQA and SIQA, all zero-shot. The splits are
validation, except ARC and OpenBookQA, which use test. Two suites exist:

1. **`mc_letter` (main suite, `UNIFIED_EVAL_PROMPT=mc`).**
   - **Prompts:** built by `prompt-samples/task_data.py` (`format_example`): the question, lettered options and
     `Answer:`. BoolQ uses yes/no. Example prompts are in `prompts_used.md`.
   - **Scoring:** the prediction is the argmax over the answer labels of log P(" X" | prompt). Logits come from the
     last hidden state through an fp32 LM head, because bf16 logits often tie between " A" and " B". Qwen splits
     " 1" into two tokens; any tokens shared by all labels are appended to the prompt, so the labels are compared on
     the one token where they differ.
   - **Batching:** one prompt per forward, with no padding, so bf16 results do not depend on batch shapes.
   - **Data:** frozen to `unified_eval/mc_data/*.jsonl` by `unified_eval/build_mc_data.py`, so every environment
     reads byte-identical data.
   - **Extra output:** the predicted-label distribution per task, which shows when a model collapses to one letter.
   - **Coverage:** every method has results in this suite.
2. **`lm_eval` (first suite).**
   - lm-evaluation-harness 0.4.9, zero-shot. Reports `acc_norm` where available, else `acc`.
   - SIQA uses `unified_eval/tasks/social_iqa_pq.yaml`, which reads the parquet branch so no dataset script is needed.
   - Coverage: the methods from before 2026-12-16 only. TOM-Pruning, Swift-SVD, D²Quant and Zero-Sum SVD were scored
     with the MC suite only, at the user's request.

WikiText-2 perplexity is implemented but switched off (`skip_ppl=True`), at the user's request.

Each result JSON also records the following, measured in the same call:

- **Params:** total, non-embedding and nonzero. Mask-based methods (GISP, Wanda, SparseGPT, TOM) are compared on the
  nonzero count. Low-rank and quantized methods pass a `param_override` (see their sections).
- **Linear MACs per token:** dense (the stored shapes) and nonzero.
- **Speed:** bf16 HF transformers on one A100, using random token ids (seed 0):
  - prefill at batch 1 × 512 tokens (median of the repeats) and batch 8 × 512;
  - greedy decode of 128 tokens after a 128-token prompt, with KV cache;
  - peak memory.

  Mask-based and fake-quantized models keep dense shapes, so they show no speedup.
- **Timing:** the eval wall-clock time.

### Job system

- **Scripts:** each run is a self-contained shell script under `jobs/`. Its header comment states the paper setting
  and every deviation from it.
- **Queue:** `jobs/worker2.sh <gpu>` moves the lowest-numbered script from `pending/` to `running/`, runs it in its
  own process group, and moves it to `done/` or `failed/` afterwards. Logs go to `logs/job_<name>.log`.
  - `jobs/STOP_gpu<id>` stops one worker after its current job; `jobs/STOP` stops all workers.
  - `jobs/switch_gpu.sh` moved the queue from GPUs 0/1 to GPU 3 at 2026-12-18 00:00. It killed and requeued the
    running jobs.
- **Numbering:** job numbers give the order.

| Jobs | What |
|---|---|
| `00`, `00b` | dense baselines (lm-eval) |
| `02`, `15` | GISP |
| `05` | SliceGPT |
| `09`, `10` | Lang-Prune |
| `21` | Wanda, SparseGPT |
| `22` | LLM-Pruner |
| `30` | Minitron |
| `40`–`45` | sanity checks on the papers' own models |
| `50`–`58` | MC-suite reruns of all of the above |
| `60` | TOM grid search |
| `61` | TOM runs |
| `70` | Swift-SVD |
| `71` | D²Quant |
| `72` | Zero-Sum SVD |

## Per-method details

For each method: the official code and commit we used, the exact settings, our changes, and how it was run.
Runtimes are wall clock on one A100 80GB, pruning plus MC evaluation.

### GISP (ACL'26)

- **Code:** https://github.com/uncc-efficient-ai/GISP @ `7702eb5`, in `GISP/`.
- **Settings:** the official C4 configs adapted to Qwen3, at
  `external_code/GISP/script/GISP/c4_qwen3/GISPv2_0_qwen3_{4b,8b,14b}_c4.yml`.
  - Calibration: C4, 2000 samples × 256 tokens.
  - Importance: global first-order structural importance (attention heads and MLP channels), applied as masks.
  - Schedule: iterative linear, 112 iterations for 4B/8B and 280 for 14B (the paper's 13B value).
  - One pruning trajectory per model, evaluated at the intermediate points 20 / 30 / 40 / 50% params (GISP's
    `eval_intermediate`). It stops after the 50% point (`GISP_STOP_AFTER_LAST_EVAL=1`).
- **Our changes (`[repro]`):**
  - Qwen3 attention support for transformers 4.53: explicit `head_dim`, a GQA head-mask hook, and `q_norm` / `k_norm`.
  - An import fix for transformers 4.50 and later.
  - With `GISP_UNIFIED_EVAL_DIR` set, the unified eval runs in place of GISP's own eval.
  - The early stop after the last eval point.
- **Jobs:** `02_gisp_*` and `15_gisp_*` (lm-eval), `50`–`52_mc_gisp_*` (MC). Environment `prune_gisp`.
- **Runtime:** 5.2 h (4B), 7.0 h (8B), 25.9 h (14B), all four sparsity points included.

### SliceGPT (ICLR'24)

- **Code:** https://github.com/microsoft/TransformerCompression @ `183cd92`, in `TransformerCompression/`.
- **Settings:** paper default.
  - 25% slicing, PCA orientation.
  - Calibration: WikiText-2, 1024 × 2048 tokens.
  - bf16 instead of the repo's fp16.
- **Our changes:** a Qwen3 model adapter (`src/slicegpt/adapters/qwen3_adapter.py`, saved in `third_party/.../added/`).
  Its import is guarded so the repo-pinned environment still works.
- **How run:** `runners/run_slicegpt_qwen3.py` calls `run_slicegpt.slicing_main`, then evaluates in the same
  process. Jobs `05_slicegpt_*` and `54_mc_slicegpt_*`; environment `prune_slicegpt`.
- **Runtime:** 45 min (4B), 1.3 h (8B), 1.9 h (14B).
- **Note:** SliceGPT adds rotation matrices for the residual stream, so the 25% slicing removes only 8.6–15.5% of
  total params.

### Minitron (NeurIPS'24), pruning only

- **Code:** NVIDIA ModelOpt https://github.com/NVIDIA/Model-Optimizer @ `66422a1`
  (`examples/megatron_bridge/prune_minitron.py`), which is the maintained official implementation. NVlabs/Minitron
  @ `fed740c` was cloned for reference only.
- **Settings:**
  - NAS auto-prune to 3e9 / 6e9 / 10e9 params, with ModelOpt defaults: at most 40% width and 20% depth, top-10
    candidates scored on 10% of MMLU.
  - `--hparams_to_skip num_attention_heads`, as in the ModelOpt Qwen3 example.
  - **No distillation**, by the user's decision. The paper's numbers are after KD, so they are not comparable.
  - Calibration: C4, 1024 × 4096. The default `nvidia/Nemotron-Post-Training-Dataset-v2` is gated for our account.
- **Our changes:**
  - C4 dataset path (datasets 4 dropped the legacy `c4` script repo).
  - `gradient_accumulation_fusion=False`, because it needs APEX and does not matter for pruning.
  - Environment fixes, listed at the bottom of `envsetup/minitron_fix.sh`.
- **How run:** pruning in `prune_minitron`, which has transformers 5.x. Then the tokenizer is re-saved, and the model
  is evaluated in `prune_slicegpt`, which has transformers 4.53. Jobs `30_minitron_*` and `57_mc_minitron_*`.
- **Runtime:** 41 min (4B), 56 min (8B), 1.4 h (14B).

### LLM-Pruner (NeurIPS'23)

- **Code:** the LLM-Pruner code inside the Lang-Prune repo (an LLM-Pruner fork that supports Qwen3), with
  Lang-Prune's multilingual importance switched off. The original https://github.com/horseee/LLM-Pruner @
  `128a07d` does not support Qwen3; we cloned it for reference.
- **Settings:** the defaults of the README's `hf_prune.py` command.
  - Pruning ratio 0.25, block-wise, Taylor `param_first` importance.
  - Layers 4 to L−2 (the README's 4..30 for 32 layers becomes 4..34 for 36 layers and 4..38 for 40 layers).
  - Calibration: 10 BookCorpus samples × 64 tokens.
  - No LoRA recovery.
- **Our changes:** the environment variable `LLMPRUNER_BOOKCORPUS=1` restores LLM-Pruner's original BookCorpus
  calibration in the fork, and BookCorpus is read from its parquet branch.
- **How run:** `LangPrune/main.py --pruner_type taylor ...` saves a pickled model; `runners/eval_pickled_model.py`
  evaluates it in bf16. Jobs `22_llmpruner_*` and `56_mc_llmpruner_*`; environment `prune_langprune`.
- **Runtime:** 7 / 11 / 17 min.

### Lang-Prune (COLM'26)

- **Code:** https://github.com/JuhaoLiang1997/LangPrune @ `0f52269`, in `LangPrune/`. It is built on LLM-Pruner:
  attention heads and MLP channels are removed for real, ranked by Taylor importance. Its addition is computing
  importance separately per calibration language and merging the scores.
- **Settings:** the paper's Qwen3 setting.
  - Pruning ratio 0.5, block-wise and global, all layers.
  - Multilingual importance, merged by max (`--multi_lang_important True --merge_methods max`).
  - 9 calibration languages (ar, iw, cs, ru, de, en, es, id, zh), 100 mC4 sequences × 128 tokens each.
  - Seed 42, Taylor `param_first`.
  - No recovery training.
- **Our changes:**
  - `--CUDA_VISIBLE_DEVICES` defaults to the inherited environment variable. It was hard-wired to "0", which sent
    GPU-1 jobs to GPU 0.
  - The BookCorpus parquet loader.
  - The `LLMPRUNER_BOOKCORPUS` switch, which is off for Lang-Prune.
- **How run:** `main.py ... --save_model`, then `runners/eval_pickled_model.py` in bf16. Jobs `10_langprune_*`,
  `09_*` (backfills the 14B speed numbers) and `55_mc_langprune_*`.
- **Runtime:** 10 / 13 / 21 min.
- **Notes:**
  - The 50% applies to the heads and channels of the pruned blocks only, so 33–36% of total params are removed.
  - On the MC suite the models answer "A" / "yes" almost always. On the lm-eval suite some tasks stay above chance.

### Wanda (ICLR'24) and SparseGPT (ICML'23)

- **Code:** the Wanda repo (`wanda-main`, which also contains the official SparseGPT port) as vendored inside ARMOR
  https://github.com/LawrenceRLiu/ARMOR @ `31a4713`. That copy is updated for current transformers.
- **Settings:** paper settings.
  - 50% unstructured or 2:4, uniform sparsity per layer.
  - Calibration: C4, 128 samples × 2048 tokens, seed 0.
  - Wanda: no weight update.
  - SparseGPT: OBS weight update, percdamp 0.01, block size 128.
  - bf16 instead of fp16.
- **How run:** `runners/run_wanda_sparsegpt.py --method {wanda,sparsegpt}`, evaluated in memory. Jobs `21_*` and
  `58_mc_*`; environment `prune_slicegpt`.
- **Runtime:** Wanda 8 / 13 / 20 min; SparseGPT 14 / 21 / 36 min.

### TOM-Pruning (NeurIPS'26)

- **Code:** https://github.com/hjc1002/TOM @ `4aaf8af`, in `TOM/external_code_TOM`. We call
  `tom_pruning.prune.prune_tom`.
- **Settings:** repo defaults.
  - Calibration: C4 train shard 00000, using the repo's sampling loop: 128 sequences × 4096 tokens, seed 0.
  - Uniform sparsity per layer, no weight update.
  - Settings from paper Sec. 5.1: 40 / 50 / 60 / 70% unstructured, 2:4 and 4:8.
  - bf16.
- **λm and σ:** neither the paper nor the repo gives values, so we grid-searched them (`runners/tom_grid.py`, jobs
  `60_tom_grid_a` and `60_tom_grid_b`, 25 points).
  - Grid setup: Qwen3-4B-Base at 70% unstructured, scored by C4-validation perplexity (shard 00000-of-00008, first
    1100 docs, 256 × 2048 tokens).
  - Winner: **λm = 1e-4, σ = 1.0** (PPL 95.75). At λm = 0 the score equals Wanda's and gives PPL 98.91.
  - The same values were used for all models and settings (`runners/tom_best.py`).
- **Our changes (`[repro]`):**
  - The Catcher copies `attention_type`, which Qwen3 reads in transformers 4.53 and later.
  - The stats pass adds a batch dimension, because Qwen3's rotary embedding needs 3-D input.
  - Optional N:M masks, Wanda-style: per group of M weights, the smallest N are zeroed. The paper uses 2:4 and 4:8,
    but the released code has no N:M option.
- **How run:** `runners/run_tom.py`, evaluated in memory, MC suite only. Jobs `61_tom_*`; environment `prune_slicegpt`.
- **Runtime:** 19 / 24 / 36 min per setting; about 7 min per grid point.

### Swift-SVD (ICML'26)

- **Code:** https://github.com/hiahei/Swift-SVD @ `58f5771`, in `compression/Swift-SVD/`, unmodified. We use:
  - `utils.svd.IncrementalSVD`: accumulates the XᵀX of each linear layer's outputs, then takes an eigendecomposition
    to get V;
  - `update_svd_weights_end.apply_full_svd_redemption`: W ← V_r V_rᵀ W.
- **Settings:** the `run_uniform.sh` setup.
  - Uniform rank allocation: r = int(m·n·ratio / (m + n)) per matrix type.
  - Ratios 0.8 / 0.6 / 0.4 of params kept.
  - Calibration: C4, 256 × 2048 tokens, seed 42, using `train_svd.py`'s sampling loop. That loop joins the docs with
    a blank line, takes a random window of 10 × seqlen characters, and keeps the first seqlen tokens.
  - fp16, 8 layers per pass.
- **Our pipeline changes** (in `runners/run_swiftsvd.py`; none to the algorithm):
  - C4 train shard 00000 is read from the Hub's json.gz, not local arrow files.
  - The SVD is computed once per model in memory, and only V[:, :r_max] is kept. The repo would write 27–108 GB of
    pickles per model.
  - The `key_post_rope` basis is skipped; only the KV-cache variant uses it.
  - Each ratio is applied to a fresh copy of the original weights.
- **Param count:** each rank-r matrix counts as r·(m + n), the paper's compression-ratio definition. The evaluated
  model still runs the dense product V_r V_rᵀ W, so its speed equals dense.
- **How run:** one job per model evaluates all three ratios. Jobs `70a`–`70c_swiftsvd_*`; environment `cmp_swift`.
- **Runtime:** 57 min (4B), 81 min (8B), 80 min (14B).

### D²Quant (NeurIPS'26)

- **Code:** https://github.com/XIANGLONGYAN/D2Quant @ `28f274e`, in `compression/D2Quant/`, with its submodule
  fast-hadamard-transform @ `4ea722e`, built in `cmp_swift`.
- **Settings:** the release CLI defaults, which are the full method.
  - Asymmetric GPTAQ, groupwise Hadamard rotation, Dual-Scale Quantizer (DSQ, on down_proj) and Deviation-Aware
    Correction (DAC).
  - Group size 128, W2 and W3.
  - Calibration: WikiText-2, 128 × 2048 tokens, seed 0. DSQ uses 15 iterations.
  - Data is prepared with the repo's `prepare_data.py` into `compression/data_d2quant/`.
- **How run:** `runners/run_d2quant.py` is the repo's `main.py` `main()` up to `model.to(DEV)`, with the unified eval
  in place of the repo's lm-eval call. Jobs `71a`–`71f_d2quant_*`.
- **Our changes:**
  1. **Untied lm_head for 4B** (in the runner). Qwen3-4B ties `lm_head` to `embed_tokens`. The repo's
     layer-norm fusion and rotation write to both modules, so a shared tensor would get the fusion and the rotation
     twice. The runner unties them first; nothing changes before quantization, and lm_head is not quantized. 8B and
     14B are not tied.
     - Check: with rotation only (`--bits 16`), Qwen3-4B WikiText-2 PPL is 7.901 dense and 7.904 rotated.
  2. **Singular-solve fallback in `d2quant/quantization/dsq_3bit.py`** (`[repro]`). The 3-bit DSQ solves a 3×3
     system per weight row, and `torch.linalg.solve` failed with "matrix is singular" on Qwen3-4B. Rows whose sign
     patterns coincide make the system singular. Only those rows now use the pseudo-inverse (the minimum-norm
     least-squares solution of the same system); every other row is computed exactly as before. The 2-bit code
     already guards against this case.
     - 8B W3 ran before this fix and did not hit the error.
- **Param count:** dense (quantization removes no params). Weights are quantized and dequantized back to bf16, since
  the repo has no packed kernels, so speed and memory equal dense.
- **Runtime:** 4B W2 29 min, 8B W2 39 min, 8B W3 39 min. About 40 s per layer for 8B.

### Zero-Sum SVD (ICML'26)

- **Code:** https://github.com/mint-vu/Zero-Sum-SVD @ `37e73f6`, in `compression/Zero-Sum-SVD/`.
- **Settings:** the official `scripts/run_multistage.sh`, which the repo says is required for any model other than
  LLaMA-7B.
  - 6 outer stages, `zero_sum` selection, `--sub_with_teacher_module`, pull-subspace correction with random samples.
  - `keep_rank_ratio` 0.3 at 60% pruning, else 0.
  - No remapping and no 8-bit quantization: pure low-rank factors in fp16.
  - Repo defaults: WikiText-2, 256 × 2048 tokens, seed 3.
  - Prune ratios 0.2 / 0.4 / 0.6.
- **Our changes (`[repro]`):**
  - `utils/model_utils.get_layers` accepts "qwen" names (LLaMA layout). The repo pins transformers 4.35.2, which
    has no Qwen3, so it runs in `cmp_swift` (transformers 4.57.3).
  - The per-stage PPL evals, which `--pull_subspace` always turns on, use `--final_eval_datasets wikitext2`. They
    were a hard-coded WikiText-2 + C4 + PTB list, and C4/PTB need local files the repo does not ship. This only
    affects evaluation.
  - `--eval_ppl`, `--eval_ppl_per_outer_stage` and `--save_after_truncation` are dropped. They only evaluate or save
    per-stage checkpoints.
- **How run:** `runners/run_zerosum.py` runs `main_zero_sum.py` with those flags, loads the saved final model (a
  pickle of `LowRankLinear` factors), evaluates it, and deletes it.
  - Unpickling skips the transformers 4.57 hook registration that `output_hidden_states` needs; the runner
    re-registers it. This affects evaluation only.
  - Params are the real factored count of the saved model.
  - Jobs `72a`–`72i_zerosum_*`.
- **Smoke test:** Qwen3-4B, 40%, only 8 calibration samples. The measured pruned ratio was 0.4000 and WikiText-2 PPL
  fell from 76.7 after stage 1 to 33.3 after stage 6.

## Sanity checks against the papers

Each check runs a method on a model from its own paper (jobs `40`–`45`, raw outputs in `results/orig_raw/`, values in
`results/orig_checks.csv`).

| Check | Setting | Ours | Paper | Verdict |
|---|---|---|---|---|
| GISP / Llama-3-8B (official config, paths only) | 40% params, C4 calibration | WikiText-2 PPL 45.91 | 46.10 (README, Tables 4/5) | matches |
| Lang-Prune / Qwen3-8B (`scripts/run_qwen.sh` unchanged) | 50%, max merge | mC4 PPL: core-9 23.51, other-16 18.63, all-25 20.39 | 18.34 / ~13.46 / 15.22 (Table 25) | about 5 PPL higher on every average; cause not found |
| SliceGPT / OPT-6.7B (repo-pinned environment, transformers 4.41) | 25% slicing, WikiText-2 1024 × 2048, fp16 | WikiText-2 PPL 11.90 | Table 1 | compare in the paper |
| SliceGPT / Phi-2 (the paper's own `run_lm_eval.py`, lm-eval 0.4.1) | 25% slicing | 5-task avg 54.57 (PIQA 69.26, HellaSwag 52.36, ARC-e 54.04, ARC-c 31.74, WinoGrande 65.43) | zero-shot table | compare in the paper |
| Minitron / Llama-3.1-8B → 4.5B | ModelOpt pruning, **no KD** | 8-task avg 41.68 (unified lm-eval) | only post-KD numbers published | not comparable |

- **GISP:** the same check also gives zero-shot avg7 58.5 / 56.1 / 49.8 / 44.8 at 20 / 30 / 40 / 50% (GISP's
  lm-eval).
- **Minitron:** the paper's Nemotron-4-15B was never released, so the check uses Llama-3.1-8B from the authors'
  follow-up report.
- **Not checked:**
  - Llama-2-7B and Aya-Expanse-8B (the main models of several papers) are gated for our Hugging Face account.
  - The ARMOR check was cancelled together with ARMOR.
  - The user chose to skip paper-model checks for TOM, Swift-SVD, D²Quant and Zero-Sum SVD.

## Methods not run

| Method | Why |
|---|---|
| SNIPER | no public code |
| ARMOR | stopped by the user on 2026-12-15. The 14B run was at 69 of 280 matrices, about 7.4 min per matrix. Jobs are in `jobs/cancelled/`. |
| GPTailor | needs fine-tuned candidate models plus a 500-trial SMAC search; dropped by the user |
| TRSP | the official code is broken and does not match the paper; dropped by the user |
| IFPruning | no official code; needs 5T-token joint pretraining; dropped by the user |
| SliderQuant | selected first, then left out by the user |

## Project history

- **2026-12-14:** first five methods queued on GPUs 0 and 1: GISP, SliceGPT, Minitron, ARMOR, Lang-Prune. Unified
  eval: lm-eval 0.4.9, 7 tasks.
- **2026-12-14:** paper-model sanity checks added (jobs `40`–`45`).
- **2026-12-15:**
  - ARMOR stopped.
  - Wanda, SparseGPT and LLM-Pruner added.
  - SIQA added to the eval; WikiText-2 PPL dropped.
- **2026-12-16:** Lang-Prune's hard-wired `CUDA_VISIBLE_DEVICES="0"` was found and fixed. It had caused OOMs when GPU-1
  jobs ran on GPU 0.
- **2026-12-16:** the user asked to rerun everything with the letter-choice prompts of `prompt-samples/task_data.py`.
  Added `UNIFIED_EVAL_PROMPT=mc` and jobs `50`–`58`. Methods that had saved a checkpoint were only re-evaluated; the
  others were pruned again.
- **2026-12-17:** TOM-Pruning added: grid search, then 6 settings × 3 models, MC suite only.
- **2026-12-18 00:00:** all work moved to GPU 3 (`jobs/switch_gpu.sh`).
- **2026-12-18:**
  - GPTailor, TRSP and IFPruning examined and dropped.
  - About 310 GB of unused checkpoints and data deleted. Small raw results were kept in `results/orig_raw/`.
  - Repo created.
- **2026-12-18:** compression methods (2026 venues) added: Swift-SVD, D²Quant and Zero-Sum SVD, on the Qwen3 models
  only, MC suite only, no checkpoints kept.
- **2026-12-18 15:45:** queue paused by the user after D²Quant 8B W3.

## Layout

- `runners/` – our drivers that call the official code:
  - `run_wanda_sparsegpt.py`, `run_slicegpt_qwen3.py`, `run_tom.py`, `tom_grid.py`, `tom_best.py`;
  - `run_swiftsvd.py`, `run_d2quant.py`, `run_zerosum.py`;
  - `eval_pickled_model.py`.
- `unified_eval/` – the shared evaluation, the MC data builder and the custom SIQA task.
- `prompt-samples/task_data.py` – the MC prompt formats. `prompts_used.md` shows real examples.
- `jobs/` – every job script, in `done/`, `failed/`, `cancelled/` and `pending/`, plus the queue workers.
- `envsetup/` – one script per Python environment, plus `freeze/<env>.txt` with the exact package versions.
- `third_party/` – for each official repo: URL, commit, our patch (`repro.patch`) and added files (`added/`).
  `restore.sh` rebuilds all the clones.
- `collect_results.py`, `export_csv.py` – regenerate the summaries and CSVs.
- `relocate.sh` – rewrites this machine's absolute paths for another machine.

Models, datasets, checkpoints, logs and the upstream clones are not in the repo.

## How to reproduce

Everything was run on Linux with NVIDIA A100 80GB GPUs, one GPU per job. The 14B jobs need the full 80 GB. Models
and datasets download from the Hugging Face Hub on first use. The Qwen3-Base models are public; the paper-model
checks also need access to the gated Meta Llama repos (`huggingface-cli login`).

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
bash envsetup/cmp_swift.sh       # ~/venvs/cmp_swift : Swift-SVD, D2Quant (+ fast-hadamard-transform, data), Zero-Sum SVD
```

The exact package versions we ended up with are in `envsetup/freeze/<env>.txt`. To match them exactly instead, run
`uv venv -p <python> ~/venvs/<env> && VIRTUAL_ENV=~/venvs/<env> uv pip install -r envsetup/freeze/<env>.txt`.

- Python versions: 3.12 (prune_slicegpt, prune_minitron, cmp_swift), 3.10 (prune_gisp, prune_langprune) and 3.11
  (prune_slicegpt_orig).
- For `cmp_swift`, still run the fast-hadamard-transform build and the data step from `envsetup/cmp_swift.sh`. The
  build needs a CUDA 12.8 toolkit (`CUDA_HOME`).

### 3. Build the letter-choice eval data

```bash
~/venvs/prune_langprune/bin/python unified_eval/build_mc_data.py   # writes unified_eval/mc_data/*.jsonl
```

### 4. Run the jobs

Every job that produced a result is in `jobs/done/`. Jobs not yet run are in `jobs/pending/`. `failed/` and
`cancelled/` are history only. A job script is self-contained. Run one directly:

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
| `40`–`45_orig_*` | each method on its paper's own model (sanity checks) | `results/orig_raw/`, `results/orig_checks.csv` |
| `50`–`58_mc_*` | the same methods, letter-choice suite | `results_mc/<method>/` |
| `60_tom_grid_*` → `61_tom_*` | TOM-Pruning λm/σ search, then 6 settings × 3 models (letter-choice suite only) | `results/tom_grid/`, `results_mc/tom/` |
| `70*_swiftsvd_*` | Swift-SVD, 3 ratios per job (MC only) | `results_mc/swiftsvd/` |
| `71*_d2quant_*` | D²Quant W2 / W3 (MC only) | `results_mc/d2quant/` |
| `72*_zerosum_*` | Zero-Sum SVD 0.2 / 0.4 / 0.6 (MC only) | `results_mc/zerosum/` |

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
| Swift-SVD (3 ratios) | 57 min | 1.4 h | 1.3 h |
| D²Quant (per bit width) | 29 min | 39 min | not yet run |

Each TOM grid point takes about 7 min.

### 5. Collect the results

```bash
python3 collect_results.py        # results/SUMMARY.md     (lm-eval suite)
python3 collect_results.py mc     # results_mc/SUMMARY.md  (letter-choice suite)
python3 export_csv.py             # results/accuracy.csv, all_results.csv, orig_checks.csv
```

## Known caveats

- **Not bit-exact:** models run in bf16 (fp16 for the SVD methods), and GPU kernels are not bit-deterministic. Expect
  small differences from our numbers.
- **"Removed" depends on the method type:**
  - Mask-based methods count zeroed weights, but the model still runs dense.
  - Low-rank methods count the factored size; Swift-SVD's evaluated model is still dense.
  - D²Quant removes nothing and uses fake quantization.

  So the speed columns only show a real speedup for structured methods that change shapes (SliceGPT, Minitron,
  LLM-Pruner, Lang-Prune).
- **Swift-SVD speed numbers:** all three Swift-SVD jobs shared GPU 3 with smoke tests for part of their run. Their
  speed numbers may therefore be too low. Accuracy is unaffected, because the MC suite runs one prompt per forward
  with no padding.
- **Collapse to one answer:** the MC suite reveals models that always answer one letter. Check `pred_dist` in the
  JSONs before reading an accuracy near chance as "some ability".
- **Lang-Prune sanity check:** about 5 PPL above the paper (see above), unexplained.
