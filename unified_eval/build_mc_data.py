"""Dump the 8 reasoning eval sets to local JSONL (raw rows, registry names from prompt-samples/task_data.py),
so every method's venv evaluates on byte-identical data without dataset scripts.
Splits match the earlier lm-eval runs: validation, except ARC and OpenBookQA (test).
Script-based repos are read from their parquet conversion branch."""
import json
import os
import sys

from datasets import load_dataset

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "prompt-samples"))
from task_data import REASONING  # noqa: E402

SPLITS = {"boolq": "validation", "piqa": "validation", "siqa": "validation", "hellaswag": "validation",
          "winogrande": "validation", "arcc": "test", "arce": "test", "obqa": "test"}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mc_data")


def load(task):
    path, config = REASONING[task]
    try:
        return load_dataset(path, config, split=SPLITS[task])
    except Exception as e:  # dataset script repos: use the auto-converted parquet branch
        print(f"{task}: {type(e).__name__}: {str(e)[:120]} -> refs/convert/parquet", flush=True)
        return load_dataset(path, config, split=SPLITS[task], revision="refs/convert/parquet")


def main():
    os.makedirs(OUT, exist_ok=True)
    for task in SPLITS:
        ds = load(task)
        with open(f"{OUT}/{task}.jsonl", "w") as f:
            for row in ds:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(task, SPLITS[task], len(ds), flush=True)


if __name__ == "__main__":
    main()
