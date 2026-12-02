"""Risk-aware adaptive step count for pi0.5's flow-matching action expert (environment independent part).

Task risk (before inference, from robot state / values already computed):
    R_task = sigmoid(w . z(s) + b),  z = (log1p(s) - mean) / std           (TaskRiskConfig, fitted by fit_risk.py)
Local signal (free with a 2-step probe): after v0 = v(x, 1) and v1 = v(x_p, t_p) on the probe point
    c = cos(v0, v1)  (straightness, ProbeFlow-style),  kappa = |v1 - v0| / |v0|  (curvature, AdaVLA-style)
computed over the real action dims only (padded dims carry no signal).
Step-count rule (AdaptiveConfig):
    theta = theta_base + alpha * R
    R > risk_hi                -> "native": the model's own uniform N-step Euler from t = 1 (worst case NFE = N)
    else probe: v0 at t = 1, x_p = x - (1 - t_p) v0, v1 at t_p
        c >= theta             -> "coarse": x = x_p - t_p v1                        (2 NFE)
        else                   -> "fine":  t_p -> 0 in fine_steps equal sub-steps, the first one reuses v1
                                                                                  (2 + fine_steps - 1 NFE)
With the defaults (t_p = 0.5, fine_steps = 8, N = 10) NFE is 2, 9 or 10, so the worst case equals the baseline.
Euler convention as lerobot pi0.5: t runs 1 -> 0, x_{t - d} = x_t - d * v(x_t, t).
"""

import math
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

SIGNALS = ("s1_track_pos", "s1_track_rot", "s2_grip_phase", "s3_dstate", "s3_dimg", "s4_chunk_pos", "s4_chunk_rot")


@dataclass
class TaskRiskConfig:
    w: list = field(default_factory=lambda: [0.0] * len(SIGNALS))
    b: float = 0.0
    mean: list = field(default_factory=lambda: [0.0] * len(SIGNALS))
    std: list = field(default_factory=lambda: [1.0] * len(SIGNALS))


@dataclass
class AdaptiveConfig:
    theta_base: float = 0.95
    alpha: float = 0.0
    risk_hi: float = 1.01          # > 1 disables the "native" shortcut
    probe_t: float = 0.5
    fine_steps: int = 8
    native_steps: int = 10
    real_dims: int = 7
    first_inference: str = "native"   # policy for the first inference of an episode (no task signals yet)
    risk: TaskRiskConfig = field(default_factory=TaskRiskConfig)

    @staticmethod
    def from_dict(d):
        d = dict(d)
        r = TaskRiskConfig(**d.pop("risk", {}))
        return AdaptiveConfig(risk=r, **d)

    def to_dict(self):
        return asdict(self)


def task_risk(s: dict, rc: TaskRiskConfig) -> float:
    x = np.array([math.log1p(max(float(s[k]), 0.0)) for k in SIGNALS])
    z = (x - np.array(rc.mean)) / np.maximum(np.array(rc.std), 1e-9)
    return float(1.0 / (1.0 + math.exp(-(float(np.dot(rc.w, z)) + rc.b))))


def straightness(v0, v1, dims):
    a, b = v0[..., :dims].flatten().float(), v1[..., :dims].flatten().float()
    return float(torch.dot(a, b) / (a.norm() * b.norm()).clamp_min(1e-12))


def curvature(v0, v1, dims):
    a, b = v0[..., :dims].float(), v1[..., :dims].float()
    return float((b - a).norm() / a.norm().clamp_min(1e-12))


class AdaptiveFlow:
    """step(x, t) -> v must evaluate the action expert on the cached prefix (batch 1)."""

    def __init__(self, step_fn):
        self.step = step_fn

    def _t(self, t, like):
        return torch.full((like.shape[0],), float(t), dtype=torch.float32, device=like.device)

    def native(self, x, n):
        for i in range(n):
            x = x - (1.0 / n) * self.step(x, self._t(1.0 - i / n, x))
        return x

    def probe(self, x0, cfg: AdaptiveConfig):
        v0 = self.step(x0, self._t(1.0, x0))
        xp = x0 - (1.0 - cfg.probe_t) * v0
        v1 = self.step(xp, self._t(cfg.probe_t, x0))
        return v0, xp, v1

    def fine_from_probe(self, xp, v1, cfg: AdaptiveConfig):
        d = cfg.probe_t / cfg.fine_steps
        x = xp - d * v1
        for j in range(1, cfg.fine_steps):
            x = x - d * self.step(x, self._t(cfg.probe_t - j * d, x))
        return x

    def run(self, x0, R, cfg: AdaptiveConfig, first=False):
        """Returns (x, info); info: branch, nfe, theta, c, kappa, R."""
        info = {"R": R, "theta": cfg.theta_base + cfg.alpha * (R if R is not None else 0.0), "c": float("nan"),
                "kappa": float("nan")}
        if (first and cfg.first_inference == "native") or (R is not None and R > cfg.risk_hi):
            info.update(branch="native", nfe=cfg.native_steps)
            return self.native(x0, cfg.native_steps), info
        v0, xp, v1 = self.probe(x0, cfg)
        info["c"], info["kappa"] = straightness(v0, v1, cfg.real_dims), curvature(v0, v1, cfg.real_dims)
        if info["c"] >= info["theta"]:
            info.update(branch="coarse", nfe=2)
            return xp - cfg.probe_t * v1, info
        info.update(branch="fine", nfe=2 + cfg.fine_steps - 1)
        return self.fine_from_probe(xp, v1, cfg), info


class VLABenchSignals:
    """Task signals for the VLABench pi0.5 agent (absolute end-effector targets, robot-base frame; the agent's state
    pos = ee_pos - robot_frame and the action pos share that frame). Call observe() before each inference and
    commit() after it with the new chunk (normalized and post-processed, (H, 7)).
    The pi0.5 VLABench model predicts actions relative to the current state (use_relative_actions); every comparison
    across inferences therefore uses the post-processed absolute targets."""

    def __init__(self, replan=10, grip_thr=0.1):
        self.replan, self.grip_thr = replan, grip_thr
        self.reset()

    def reset(self):
        self.state = self.prev_state = None
        self.imgs = self.prev_imgs = None
        self.chunk_n = self.chunk_p = None          # previous chunk
        self.disagree = (0.0, 0.0)                   # s4 (pos m, rot rad) from the previous cycle

    def observe(self, state7, imgs):
        self.prev_state, self.prev_imgs = self.state, self.imgs
        self.state = np.asarray(state7, dtype=np.float64)
        self.imgs = [np.asarray(i, dtype=np.float32) for i in imgs]

    @property
    def first(self):
        return self.chunk_p is None

    def compute(self):
        s = dict.fromkeys(SIGNALS, 0.0)
        if self.first:
            return s
        last_cmd = self.chunk_p[self.replan - 1]
        s["s1_track_pos"] = float(np.linalg.norm(self.state[:3] - last_cmd[:3]))
        d = self.state[3:6] - last_cmd[3:6]
        s["s1_track_rot"] = float(np.linalg.norm((d + np.pi) % (2 * np.pi) - np.pi))
        g = self.chunk_p[self.replan - 1:, 6] >= self.grip_thr
        s["s2_grip_phase"] = float(np.any(g[1:] != g[:-1]))
        if self.prev_state is not None:
            s["s3_dstate"] = float(np.linalg.norm(self.state[:3] - self.prev_state[:3]))
            s["s3_dimg"] = float(np.mean([np.abs(a - b).mean() for a, b in zip(self.imgs, self.prev_imgs)]))
        s["s4_chunk_pos"], s["s4_chunk_rot"] = self.disagree
        return s

    def commit(self, chunk_n, chunk_p):
        # overlap of the new chunk with the previous chunk's not-yet-executed actions, in absolute (post-processed)
        # coordinates: the model's actions are relative to the state at inference time, so the normalized chunks of two
        # inferences have different reference points. Needs H > replan.
        if self.chunk_p is not None and chunk_p.shape[0] > self.replan:
            H = chunk_p.shape[0]
            d = np.asarray(chunk_p)[: H - self.replan] - self.chunk_p[self.replan:]
            self.disagree = (float(np.linalg.norm(d[:, :3], axis=1).mean()),
                             float(np.linalg.norm((d[:, 3:6] + np.pi) % (2 * np.pi) - np.pi, axis=1).mean()))
        self.chunk_n, self.chunk_p = np.asarray(chunk_n), np.asarray(chunk_p)
