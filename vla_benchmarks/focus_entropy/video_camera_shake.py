"""Camera shake of the RoboCasa eval videos (robot-mounted camera, so camera motion = mobile base motion).

For every video (eval_episode_<i>.mp4, 20 fps) the global image shift between consecutive frames is estimated with
phase correlation (cv2.phaseCorrelate) on the upper 45 % of the frame (wall / counter top, mostly free of the arm).
Per episode: shake = mean |shift| (px / frame) over the episode, jitter = mean |shift_t - shift_{t-1}| (back-and-forth,
not steady driving), moving = fraction of frames with |shift| > 0.5 px. Compared between success and failure and
between arms on the same scenes.
usage (RoboCasa venv, has cv2): python video_camera_shake.py <arm_dir> [<arm_dir> ...]
  (arm_dir as eval_logs/focus_entropy/closed_seed4000/always2; output <arm_dir>/camera_shake.json)
"""

import glob
import json
import os
import sys

import cv2
import numpy as np


def shifts(path):
    cap = cv2.VideoCapture(path)
    prev, out = None, []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        g = g[: int(g.shape[0] * 0.45)]
        if prev is not None:
            (dx, dy), _ = cv2.phaseCorrelate(prev, g)
            out.append((dx, dy))
        prev = g
    return np.array(out)


for arm in sys.argv[1:]:
    res = {}
    for p in sorted(glob.glob(f"{arm}/part*")):
        if not os.path.exists(f"{p}/eval_info.json"):
            continue
        info = json.load(open(f"{p}/eval_info.json"))
        for t in info["per_task"]:
            for i, ok in enumerate(t["metrics"]["successes"]):
                v = f"{p}/videos/{t['task_group']}_0/eval_episode_{i}.mp4"
                if not os.path.exists(v):
                    continue
                s = shifts(v)
                m = np.linalg.norm(s, axis=1)
                res[f"{t['task_group']}/{i}"] = {"ok": bool(ok), "shake": float(m.mean()),
                                                 "jitter": float(np.linalg.norm(np.diff(s, axis=0), axis=1).mean()),
                                                 "moving": float((m > 0.5).mean()), "frames": int(len(s) + 1)}
    json.dump(res, open(f"{arm}/camera_shake.json", "w"), indent=1)
    ok = np.array([r["ok"] for r in res.values()])
    print(f"== {arm}: {len(res)} videos ({ok.sum()} success)")
    for k in ("shake", "jitter", "moving"):
        v = np.array([r[k] for r in res.values()])
        print(f"  {k:7s} success median {np.median(v[ok]):.3f} | failure median {np.median(v[~ok]):.3f}")
