# Upstream code used in this reproduction

Each folder records the official repo, the exact commit we used, and our changes (`repro.patch` = `git diff` of tracked files; `added/` = new files we created inside the upstream tree). Recreate with:

```bash
git clone <url> <path> && git -C <path> checkout <commit>
git -C <path> apply third_party/<name>/repro.patch && cp -r third_party/<name>/added/. <path>/
```

| path in this project | upstream | commit | modified |
|---|---|---|---|
| `ARMOR` | https://github.com/LawrenceRLiu/ARMOR.git | `31a4713` | yes |
| `GISP` | https://github.com/uncc-efficient-ai/GISP.git | `7702eb5` | yes |
| `LangPrune` | https://github.com/JuhaoLiang1997/LangPrune.git | `0f52269` | yes |
| `LLM-Pruner` | https://github.com/horseee/LLM-Pruner.git | `128a07d` | no |
| `Minitron` | https://github.com/NVlabs/Minitron.git | `fed740c` | no |
| `Model-Optimizer` | https://github.com/NVIDIA/Model-Optimizer.git | `66422a1` | yes |
| `TransformerCompression` | https://github.com/microsoft/TransformerCompression.git | `183cd92` | yes |
| `TOM/external_code_TOM` | https://github.com/hjc1002/TOM | `4aaf8af` | yes |
| `compression/D2Quant` | https://github.com/XIANGLONGYAN/D2Quant | `28f274e` | yes (+ submodule `fast-hadamard-transform` @ `4ea722e`) |
| `compression/SliderQuant` | https://github.com/deep-optimization/SliderQuant | `bf2641e` | no |
| `compression/Swift-SVD` | https://github.com/hiahei/Swift-SVD | `58f5771` | no |
| `compression/Zero-Sum-SVD` | https://github.com/mint-vu/Zero-Sum-SVD | `37e73f6` | yes |
| `GPTailor/external_code` | https://github.com/Guinan-Su/auto-merge-llm | `c45aaac` | no |
| `TRSP/external_code` | https://github.com/fmk345/TRSP | `9fb3435` | no |
