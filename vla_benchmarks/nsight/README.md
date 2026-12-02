# Profiling the original pi0.5 (bf16) with Nsight

Runs the unmodified LIBERO-finetuned pi0.5 on saved, already-preprocessed LIBERO observations, so the
profiling machine needs no simulator (no LIBERO / MuJoCo).

## Files

| File | What it is |
|---|---|
| `profile_pi05.py` | Loads the model, runs warm-up and then a measured region between `cudaProfilerStart/Stop`, with NVTX ranges |
| `sample_inputs.pt` | 4 preprocessed observations (libero_10 tasks 0-2, libero_object task 0): two 360x360 camera images, 8-d state, 200 language tokens |
| `dump_inputs.py` | How `sample_inputs.pt` was made (needs LIBERO; only to regenerate) |
| model checkpoint | `vla_models/pi05_libero_finetuned/` (7.0 GB), Hugging Face `lerobot/pi05_libero_finetuned_v044` |

## Ready-made report

`reports/pi05_nsys.nsys-rep`: Nsight Systems 2026.4.1, eager, 5 measured inferences after 3 warm-up
(GPU shared with another job at capture time, so absolute times are noisy). CPU sampling was off (the container
has no perf_event access); CUDA, NVTX, cuBLAS and cuDNN traces are complete.

## Setup on another machine

```bash
git clone <this lerobot repo> lerobot && cd lerobot           # same commit as the experiments
uv sync --locked --extra pi                                   # torch 2.11 (cu128), transformers 5.5
hf download lerobot/pi05_libero_finetuned_v044 --local-dir vla_models/pi05_libero_finetuned
# copy vla_benchmarks/nsight/ (scripts + sample_inputs.pt, ~12 MB)
.venv/bin/python vla_benchmarks/nsight/profile_pi05.py --iters 3   # sanity run, prints latency
```

The model is 4.14 B parameters in bf16 and needs about 10 GB of GPU memory.

## NVTX ranges

```
inference                one predict_action_chunk call -> 50 x 7 action chunk
  preprocess_images
  embed_prefix           SigLIP vision tower on both cameras + language/state token embedding
  vlm_prefix             PaliGemma Gemma language model over image/text/state tokens (builds the KV cache)
  denoise_step_0..9      action expert (Gemma 300M-class), one flow-matching Euler step each, 50 action tokens
```
`--layer-nvtx` adds `vision`, `vlm.L<i>` and `expert.L<i>` ranges (small host overhead; leave it off for timing).

## Nsight Systems (timeline)

```bash
nsys profile -t cuda,nvtx,cublas,cudnn,osrt \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  -o pi05_nsys --force-overwrite true \
  .venv/bin/python vla_benchmarks/nsight/profile_pi05.py --iters 5 --warmup 3
nsys stats --report nvtx_sum,cuda_gpu_kern_sum pi05_nsys.nsys-rep
```

## Nsight Compute (kernel metrics)

A full pi0.5 inference launches thousands of kernels, so restrict the range, e.g. one denoising step:

```bash
ncu --profile-from-start off --nvtx --nvtx-include "denoise_step_9/" \
  --set full -o pi05_ncu_step9 \
  .venv/bin/python vla_benchmarks/nsight/profile_pi05.py --iters 1 --warmup 2 --layer-nvtx
```
Use `--nvtx-include "vlm_prefix/"` for the VLM pass, or `"expert.L0/"` (with `--layer-nvtx`) for a single
expert layer. Add `--launch-count N` to cap the number of profiled kernels.

## Options

| Flag | Default | Meaning |
|---|---|---|
| `--model` | `./vla_models/pi05_libero_finetuned` | checkpoint directory |
| `--inputs` | `./vla_benchmarks/nsight/sample_inputs.pt` | saved inputs |
| `--input-index` | 0 | which saved observation (0-3) |
| `--iters` / `--warmup` | 5 / 3 | measured / warm-up inferences |
| `--compile` | off (eager) | use the checkpoint's `torch.compile(mode="max-autotune")`; long first compile, fused kernels |
| `--layer-nvtx` | off | per-layer NVTX ranges |

Latency check in the dev container (RTX 5090, eager, GPU shared with another user's job): 186-275 ms per
50-action chunk; numbers on a dedicated GPU will be lower and less noisy.
