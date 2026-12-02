# Risk-aware adaptive step count for pi0.5 (VLABench)

Edge-accelerator study: the action expert's step count (NFE) drives DDR weight traffic, so the hardware picks it per
inference from a task-risk score (robot state, before inference) and a local straightness signal (free with a
2-step probe), with a worst case equal to the native 10 steps.

| file | role |
|---|---|
| `adaptive_flow.py` | task risk `R = sigmoid(w . z(log1p s) + b)`, probe (v0 at t=1, v1 at t=0.5, c = cos, kappa), branches coarse (2 NFE) / fine (2+7) / native (10), VLABench task signals |
| `vlabench_adaptive.py` | wraps `actioncache/vlabench_eval.py` (unchanged): `--as_mode shadow` (robot runs native, logs signals + both branch results) or `closed` (robot runs the adaptive chunk, `--as_params`, `--as_force` for fixed-branch ablations) |
| `fit_risk.py` | labels "coarse not acceptable" (err / rotation jitter / gripper flip vs native), fits w, b (5-fold CV by episode), AUC per signal, simulates local-only / task-only / combined policies, writes `adaptive_params.json` |

## Signals (VLABench, absolute end-effector targets in the robot-base frame)
- s1 tracking error: |state pos - last commanded pos| (m) and wrapped rotation (rad); end-effector space (the
  observation has no joint positions)
- s2 gripper phase: open/closed switch among the previous chunk's not-yet-executed actions
- s3 observation change: |delta state pos| between inferences, mean |delta image| (grayscale, all cameras)
- s4 chunk disagreement (previous cycle): overlap of consecutive chunks in absolute coordinates, pos (m) / rot (rad)

The model predicts actions relative to the current state (`use_relative_actions`), so every cross-inference
comparison uses post-processed absolute targets. `chunk_size` is 10; `--replan 5` (the model's `n_action_steps`)
leaves the 5-action overlap s2 / s4 need. The base SR at replan 10 (paper protocol, 37.4 +- 2.3%) does not apply;
the test shadow run is the replan-5 baseline.

## Runs (eval_logs/vlabench/adaptive/)
- `shadow_calib/` task seeds 100000+ (5 per task): fit the risk model and thresholds
- `shadow_test/` test seeds 42+ (20 per task): replan-5 baseline SR + out-of-sample check of the fitted rule
- closed loop on the test seeds: adaptive, `--as_force coarse` (fixed 2 NFE)
