"""Print 'lambda_m sigma' with the lowest C4-validation PPL from the TOM grid TSV (exit 1 if grid incomplete)."""
import csv, sys
path = "/workspace/S115065538/pruning_reproduction/results/tom_grid/Qwen3-4B-Base_sp0.7.tsv"
need = int(sys.argv[1]) if len(sys.argv) > 1 else 25
rows = list(csv.DictReader(open(path), delimiter="\t"))
if len(rows) < need:
    sys.exit(1)
b = min(rows, key=lambda r: float(r["c4val_ppl"]))
print(b["lambda_m"], b["sigma"])
