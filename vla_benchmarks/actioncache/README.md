# ActionCache (arXiv 2607.06370v2) on lerobot pi0.5 + VLABench

Re-implementation of ActionCache with the paper's settings; no lerobot or VLABench source is modified (VLABench gets
only the CI's one-line `constant.py` guard).

| file | role |
|---|---|
| `actioncache.py` | sparse ternary projection, cache (LRU/LFU/FIFO/Random, pending buffer, commit on success), `CachedPI05Sampler` (same Euler loop as lerobot `euler_integrate`) |
| `vlabench_eval.py` | VLABench driver: official `Evaluator.evaluate_single_episode`, openpi-client agent logic, prefill / test phases, per-inference logs |
| `merge_prefill.py` | merge parallel prefill shards into one cache file |
| `../setup_vlabench.sh` | VLABench venv (`vla_benchmarks/vlabench/.venv`, mujoco 3.2.2, dm-control 1.0.22) |
| `../../vla_models/pi05_vlabench_primitive/` | lerobot view of `VLABench/pi05-primitive-10task` (see its README_LOCAL.md) |

## Settings (paper Table 5 / Sec. 4.1)
d = 500, p = 0.01, projection seed 42, key = VLM output embeddings (prefix last_hidden_state, D = 1,982,464),
T_hit = 0.85, N = 10, N_hit in {0, 1, 2}, H = 10, execution horizon 10, LRU, capacity 3,000 (default) / 10,000
(Table 1), 10 primitive tasks round-robin, prefill with T_hit = 1 on seeds disjoint from test, 4 noise seeds x 200
test episodes (seeds 42+i, 20 per task).

## Verified (CPU, 2026-10-21)
- base path == `PI05Pytorch.sample_actions` bit-exactly (max |diff| 0.0); D = 1,982,464
- prompt ids == openpi `PaligemmaTokenizer` (discrete_state_input=False); normalizer q01/q99 == openpi norm_stats
- projection: 9,912 (+1) and 9,912 (-1) per row, matches dense R h, preserves cosine (0.891 vs 0.895)
- cache: LRU/LFU/FIFO eviction, commit-on-success, merge; 2,280 B/entry (50 entries = 114 KB as in the paper)
- not yet run on GPU / in the simulator (no idle GPU) -> first step: base SR check (paper 38.8%, model card track_1 40.6%)

## Run (idle GPU <g> only; EGL renders on the same GPU)
```bash
PY=vla_benchmarks/vlabench/.venv/bin/python; E="CUDA_VISIBLE_DEVICES=<g> MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0"  # EGL index is relative to the visible GPUs
O=eval_logs/vlabench/actioncache
# 1) base model (NFE 10, also --nfe 1 / 2 for the "simple NFE reduction" rows), one noise seed per process
env $E $PY vla_benchmarks/actioncache/vlabench_eval.py --phase test --mode base --nfe 10 --noise_seed 0 --out $O
# 2) prefill per N_hit (shards in parallel, then merge)
env $E $PY vla_benchmarks/actioncache/vlabench_eval.py --phase prefill --n_hit 1 --capacity 10000 --worker 0 --n_workers 2 --out $O
$PY vla_benchmarks/actioncache/merge_prefill.py $O/prefill_nhit1_C10000.pt $O/prefill_actioncache_nhit1_*_w*of2.cache.pt
# 3) test
env $E $PY vla_benchmarks/actioncache/vlabench_eval.py --phase test --mode actioncache --n_hit 1 --t_hit 0.85 \
    --capacity 10000 --cache_in $O/prefill_nhit1_C10000.pt --noise_seed 0 --out $O
```
Outputs: `<tag>.jsonl`, one line per episode (success, progress, intention, steps, hits, per-inference sim / NFE /
emb / vlm / key / lookup / action-head latency).

## Assumptions (paper does not specify)
padded action dims on a hit = zeros (`--pad_fill`); a hit refreshes LRU recency / LFU count; each noise seed starts
from the same prefilled snapshot; crashed episodes are dropped as in the official `evaluate()`.
