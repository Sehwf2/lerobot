"""Local viewer: videos of every entropy-risk closed-loop arm next to always-2-step on the same scene (seed 4000).

Arms (risk >= frozen threshold 1.49 triggers the intervention):
  closed_seed4000/adaptive          risky -> 10 denoising steps                        (focus_log.npz: steps)
  replan_seed4000/adaptive          risky -> execute a few actions, re-infer            (replan_log.npz: short)
  rtc_seed4000/adaptive_rtc         same with RTC guidance                              (short)
  hybrid_seed4000/adaptive_n3 / n10 risky -> 3 / 10 actions, re-infer 10 steps + RTC    (short, reinfer)
Base: closed_seed4000/always2 (its risk was logged too, never acted on). Log episode e (1..100 per part) is task
(e-1)//20, episode (e-1)%20 of that part's per_task order; videos exist for episodes 0..9 of every task.
Writes eval_logs/focus_entropy/viewer_adaptive_steps/risk/index.html with relative symlinks to the videos (served by
the local http.server on port 8765 at /risk/).
usage: python build_risk_viewer.py
"""

import glob
import json
import os

import numpy as np

E = "eval_logs/focus_entropy"
OUT = f"{E}/viewer_adaptive_steps/risk"
THR = json.load(open(f"{E}/focus_risk_threshold.json"))["threshold_top30"]
ARMS = {"base": ("closed_seed4000/always2", "항상 2-step (기준)"),
        "steps10": ("closed_seed4000/adaptive", "위험 → 10-step"),
        "replan": ("replan_seed4000/adaptive", "위험 → 남은 chunk 버리고 재추론"),
        "rtc": ("rtc_seed4000/adaptive_rtc", "위험 → 재추론 + RTC"),
        "hyb3": ("hybrid_seed4000/adaptive_n3", "하이브리드: 위험 → 3칸 후 10-step+RTC 재추론"),
        "hyb10": ("hybrid_seed4000/adaptive_n10", "하이브리드: 위험 → 10칸 후 10-step+RTC 재추론")}


def load(arm, d):
    eps = {}
    for p in sorted(glob.glob(f"{E}/{d}/part*")):
        info = json.load(open(f"{p}/eval_info.json"))
        tasks = [t["task_group"] for t in info["per_task"]]
        succ = {(t["task_group"], i): bool(x) for t in info["per_task"] for i, x in enumerate(t["metrics"]["successes"])}
        lf = glob.glob(f"{p}/*_log.npz")[0]
        L = np.load(lf)
        for e in np.unique(L["episode"]):
            task, i = tasks[(e - 1) // 20], int((e - 1) % 20)
            if i >= 10:
                continue
            k = L["episode"] == e
            risk = L["risk"][k]
            if "short" in L.files:
                act = L["short"][k]
            elif arm == "steps10":
                act = L["steps"][k] == 10
                act[0] = False                      # first inference of an episode always uses 10 steps (no risk yet)
            else:
                act = np.zeros(k.sum(), bool)
            reinf = L["reinfer"][k] if "reinfer" in L.files else np.zeros(k.sum(), bool)
            inf = [[int(s), None if np.isnan(r) else round(float(r), 2), bool(a), bool(ri)]
                   for s, r, a, ri in zip(L["step"][k], risk, act, reinf)]
            v = f"{E}/{d}/{os.path.basename(p)}/videos/{task}_0/eval_episode_{i}.mp4"
            if not os.path.exists(v):
                continue
            link = f"v/{arm}_{task}_{i}.mp4"
            dst = f"{OUT}/{link}"
            if not os.path.lexists(dst):
                os.symlink(os.path.relpath(v, os.path.dirname(dst)), dst)
            eps[(task, i)] = {"ok": succ[(task, i)], "inf": inf, "src": link}
    return eps


os.makedirs(f"{OUT}/v", exist_ok=True)
D = {a: load(a, d) for a, (d, _) in ARMS.items()}
SR = {}
for a, (d, _) in ARMS.items():
    s = [bool(x) for f in glob.glob(f"{E}/{d}/part*/eval_info.json") for t in json.load(open(f))["per_task"]
         for x in t["metrics"]["successes"]]
    SR[a] = round(100 * sum(s) / len(s), 1)
keys = sorted(set.intersection(*[set(v) for v in D.values()]))
data = {"thr": round(THR, 2), "arms": {a: {"label": l, "sr": SR[a]} for a, (_, l) in ARMS.items()},
        "scenes": [{"task": t, "ep": i, **{a: D[a][(t, i)] for a in ARMS}} for t, i in keys]}
html = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "risk_viewer_template.html")).read()
open(f"{OUT}/index.html", "w").write(html.replace("__DATA__", json.dumps(data, ensure_ascii=False)))
print(f"{len(keys)} scenes x {len(ARMS)} arms -> {OUT}/index.html; SR {SR}")
