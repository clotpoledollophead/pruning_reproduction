"""SliceGPT on Qwen3 + unified eval in the same process. All CLI args go to run_slicegpt.py's parser,
plus --out/--method/--hf_model (consumed here)."""
import logging, os, sys
R = "/workspace/S115065538/pruning_reproduction"
sys.path.insert(0, f"{R}/TransformerCompression/experiments"); sys.path.insert(0, f"{R}/unified_eval")
out = sys.argv[sys.argv.index("--out") + 1]; hf_model = sys.argv[sys.argv.index("--hf_model") + 1]
for k in ("--out", "--hf_model"):
    i = sys.argv.index(k); del sys.argv[i:i + 2]
import torch
import run_slicegpt
from slicegpt import utils
from unified_eval import evaluate
utils.configure_logging(log_to_console=True, log_to_file=False, level=logging.INFO)
args = run_slicegpt.slicing_arg_parser()
run_slicegpt.process_slicing_args(args)
model_adapter, tok = run_slicegpt.slicing_main(args)
model = model_adapter.model.cuda().eval()
model.config.use_cache = False
evaluate(model, tok, out, meta={"method": "SliceGPT", "model": hf_model, "sparsity": args.sparsity,
                                "cal_dataset": args.cal_dataset, "cal_nsamples": args.cal_nsamples,
                                "dtype": args.dtype})
