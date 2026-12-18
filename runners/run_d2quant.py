"""D²Quant (NeurIPS'26) on Qwen3-Base, unified MC eval on the in-memory (fake-)quantized model.

Official code: github.com/XIANGLONGYAN/D2Quant cloned to compression/D2Quant (commit 28f274e), used unmodified.
This script is main.py's main() verbatim up to model.to(DEV) (release CLI defaults = full D²Quant: asymmetric
GPTAQ + groupwise Hadamard rotation + DSQ + DAC; WikiText-2 calibration 128 x 2048, seed 0, group size 128),
then calls the unified eval instead of the repo's lm-eval. Extra CLI args are passed to the repo's parser, e.g.
  run_d2quant.py --out results_mc/d2quant/Qwen3-4B-Base_w2.json -- --model Qwen/Qwen3-4B-Base --bits 2 --group-size 128 --dsq --dac
Weights stay in bf16 after quantize-dequantize (repo has no packed kernels), so speed/memory numbers equal dense.
"""
import argparse, os, sys, time
R = "/workspace/S115065538/pruning_reproduction"
os.environ.setdefault("D2QUANT_DATA_ROOT", f"{R}/compression/data_d2quant")
sys.path.insert(0, f"{R}/compression/D2Quant")
sys.path.insert(0, f"{R}/unified_eval")
import transformers  # noqa: E402
from d2quant import cli, config, data, model_utils  # noqa: E402
from d2quant.quantization import gptq, pipeline  # noqa: E402
from d2quant.rotation import transforms  # noqa: E402
import main as d2main  # noqa: E402  (setup_logger)
from unified_eval import evaluate  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
a, rest = ap.parse_known_args()
sys.argv = [sys.argv[0]] + [x for x in rest if x != "--"]
args = cli.parse_args()
transformers.set_seed(args.seed)
name = os.path.basename(os.path.normpath(args.model))
os.makedirs(args.log_dir, exist_ok=True)
logger = d2main.setup_logger(os.path.join(args.log_dir, f"{name}_w{args.w_bits}_g{args.w_groupsize}.log"))

t0 = time.time()
model = model_utils.get_model(args.model, args.hf_token)
model.eval()
from unified_eval import param_counts  # noqa: E402
params0 = param_counts(model)
if model.config.tie_word_embeddings:
    # [repro] Qwen3-4B ties lm_head to embed_tokens; the repo's fuse_layer_norms / rotate_model write .data of
    # both, so a shared tensor would get the final-norm fusion and the rotation twice. Untie first (identical
    # function before quantization; lm_head is not quantized). Not needed for 8B/14B (untied).
    import torch
    model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())
    model.config.tie_word_embeddings = False
    print("[repro] untied lm_head from embed_tokens", flush=True)
if args.rotate:
    transforms.fuse_layer_norms(model, args)
    transforms.rotate_model(model, args)
    config.cleanup_memory(verbose=False)
if args.w_bits < 16:
    loader = data.get_loaders(args.cal_dataset, nsamples=args.nsamples, seed=args.seed, model=args.model,
                              seqlen=model.seqlen)
    if args.backend == "gptaq":
        pipeline.quantize_model(model, loader, config.DEV, args, logger)
    elif args.backend == "gptq":
        gptq.gptq_fwrd(model, loader, config.DEV, args)
    else:
        gptq.rtn_fwrd(model, config.DEV, args)
model.to(config.DEV)
qs = time.time() - t0
print(f"[repro] quantization took {qs/60:.1f} min", flush=True)

tok = transformers.AutoTokenizer.from_pretrained(args.model)
model.config.use_cache = False
L = model.config.num_hidden_layers
import torch
lin = sum(m.weight.numel() for m in model.model.layers.modules() if isinstance(m, torch.nn.Linear))
meta = {"method": "D2Quant", "model": args.model, "bits": args.w_bits, "group_size": args.w_groupsize,
        "backend": args.backend, "rotate": args.rotate, "dsq": args.dsq, "dac": args.dac,
        "cal": f"{args.cal_dataset} {args.nsamples}x{model.seqlen} seed{args.seed}", "quant_seconds": qs,
        "note": "weight-only fake quant (dequantized bf16 weights); speed = dense. avg bits of linear layers "
                "excl. scales/zeros = bits",
        "linear_params": lin}
os.environ["UNIFIED_EVAL_PROMPT"] = "mc"
evaluate(model, tok, a.out, meta=meta, param_override=params0)
