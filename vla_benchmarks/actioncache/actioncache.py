"""ActionCache (Oi et al., arXiv 2607.06370v2) for lerobot's pi0.5: training-free action-head acceleration by reusing
intermediate action chunks of past successful generations.

Paper -> code mapping (section numbers refer to the paper):
  key   (3.2)  k_t = R h_t, h_t = concatenated VLM output embeddings = prefix last_hidden_state (after the final norm)
               of all prefix tokens, flattened: (968 tokens x 2048) = 1,982,464 = Table 5's D for pi0.5 on VLABench
               (3 cameras x 256 image tokens + 200 language tokens). R in {-1,0,+1}^{d x D}, each row has pD/2 entries
               +1 and pD/2 entries -1 at uniformly random positions, fixed once (seed 42; Fig. 8 sweeps seeds 42..44).
  lookup (3.2) top-1 cosine similarity over all cache keys; hit iff s_max > T_hit.
  hit          start from the retrieved intermediate chunk at flow time tau = (N - N_hit)/N and run N_hit Euler steps
               under the current condition (N_hit = 0: execute the retrieved chunk directly).
  miss  (3.3)  full N-step generation from Gaussian noise; the intermediate chunk after N - N_hit steps is paired
               with k_t in a pending buffer, committed to the cache only if the episode succeeds, else discarded.
  replacement  LRU (default), LFU, FIFO, Random; capacity C.
Conventions: the paper's tau runs 0 (noise) -> 1 (action); lerobot's t = 1 - tau runs 1 -> 0 with dt = -1/N
(euler_integrate). "After N - N_hit steps" is the same state in both.

Choices the paper leaves open (marked ASSUMPTION below):
  - stored value = the 7 real action dims of the (H, max_action_dim) chunk, fp32 (with the 500-dim fp32 key this is
    2,280 B/entry, matching Sec. 4.4: 50 entries = 114 KB). On a hit with N_hit > 0 the 25 padded dims are refilled
    with zeros (pad_fill="zeros"), lerobot's own convention for lifting a 7-dim action into the model's 32-dim space
    (pad_vector). Measured on this checkpoint: the padded dims of a stored x_t stay ~= the initial noise (corr 0.999),
    so any 7-dim refill perturbs a same-observation refinement slightly (mean |da| 0.042 zeros / 0.037 t*noise /
    0.09 N(0,1) for N_hit=1); storing all 32 dims ("full") would be exact but costs 3,280 B/entry.
  - a hit refreshes LRU recency / LFU count of the retrieved entry; hits are not re-inserted (paper: insert on miss).
"""

import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from lerobot.policies.common.vla_utils import make_att_2d_masks
from lerobot.policies.pi05.modeling_pi05 import prepare_attention_masks_4d
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS


@dataclass
class ActionCacheConfig:
    enabled: bool = True
    n_hit: int = 1                  # NFE on a hit (paper evaluates 0, 1, 2)
    t_hit: float = 0.85             # hit threshold (pi0.5 default)
    capacity: int = 3000            # default 3,000; Table 1 / LIBERO use 10,000
    key_dim: int = 500              # d
    density: float = 0.01           # p
    proj_seed: int = 42
    policy: str = "lru"             # lru | lfu | fifo | random
    action_dims: int = 7            # real action dims stored per token
    pad_fill: str = "zeros"         # padded dims on a hit with N_hit > 0: zeros | t_noise | noise


class SparseTernaryProjection:
    """k = R h with R in {-1,0,1}^{d x D}: per row round(pD/2) +1's and round(pD/2) -1's (Li, Hastie, Church 2006)."""

    def __init__(self, D: int, d: int, p: float, seed: int, device):
        m = int(round(p * D / 2))
        rng = np.random.default_rng(seed)
        idx = np.stack([rng.choice(D, size=2 * m, replace=False) for _ in range(d)])  # (d, 2m)
        self.pos = torch.as_tensor(idx[:, :m], dtype=torch.long, device=device)
        self.neg = torch.as_tensor(idx[:, m:], dtype=torch.long, device=device)
        self.D, self.d, self.m = D, d, m

    def __call__(self, h: torch.Tensor) -> torch.Tensor:
        h = h.reshape(-1).float()
        assert h.numel() == self.D, f"key source has {h.numel()} dims, projection built for {self.D}"
        return h[self.pos].sum(-1) - h[self.neg].sum(-1)


class ActionCache:
    """Fixed-capacity key/value store on the GPU with top-1 cosine retrieval and a pending buffer per episode."""

    def __init__(self, cfg: ActionCacheConfig, horizon: int, device, seed: int = 0):
        self.cfg, self.H, self.device = cfg, horizon, device
        C, d = cfg.capacity, cfg.key_dim
        self.keys = torch.zeros(C, d, device=device)            # L2-normalized keys
        self.values = torch.zeros(C, horizon, cfg.action_dims, device=device)
        self.valid = torch.zeros(C, dtype=torch.bool, device=device)
        self.last_used = np.zeros(C, dtype=np.int64)              # LRU clock
        self.inserted = np.zeros(C, dtype=np.int64)               # FIFO clock
        self.count = np.zeros(C, dtype=np.int64)                  # LFU reference count
        self.clock = 0
        self.size = 0
        self.pending: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.rng = np.random.default_rng(seed)

    # ---- retrieval -------------------------------------------------------------------------------------
    def lookup(self, k: torch.Tensor):
        if self.size == 0:
            return None, -1.0
        kn = k / k.norm().clamp_min(1e-12)
        s, i = (self.keys[: self.size] @ kn).max(0)   # entries 0..size-1 are always valid (filled in order)
        return int(i), float(s)

    def touch(self, i: int):
        self.clock += 1
        self.last_used[i] = self.clock
        self.count[i] += 1

    # ---- population --------------------------------------------------------------------------------------
    def add_pending(self, k: torch.Tensor, v: torch.Tensor):
        self.pending.append((k.detach().clone(), v.detach().float().clone()))

    def end_episode(self, success: bool) -> int:
        n = 0
        if success:
            for k, v in self.pending:
                self._insert(k, v)
                n += 1
        self.pending = []
        return n

    def _victim(self) -> int:
        if self.cfg.policy == "lru":
            return int(np.argmin(self.last_used))
        if self.cfg.policy == "lfu":   # least count; ties -> least recently used
            return int(np.lexsort((self.last_used, self.count))[0])
        if self.cfg.policy == "fifo":
            return int(np.argmin(self.inserted))
        if self.cfg.policy == "random":
            return int(self.rng.integers(self.cfg.capacity))
        raise ValueError(self.cfg.policy)

    def _insert(self, k: torch.Tensor, v: torch.Tensor):
        if self.size < self.cfg.capacity:
            i = self.size
            self.size += 1
        else:
            i = self._victim()
        self.clock += 1
        self.keys[i] = k / k.norm().clamp_min(1e-12)
        self.values[i] = v
        self.valid[i] = True
        self.last_used[i] = self.inserted[i] = self.clock
        self.count[i] = 0

    @property
    def full(self) -> bool:
        return self.size >= self.cfg.capacity

    # ---- persistence -------------------------------------------------------------------------------------
    def state_dict(self):
        n = self.size
        return {"keys": self.keys[:n].cpu(), "values": self.values[:n].cpu(), "last_used": self.last_used[:n].copy(),
                "inserted": self.inserted[:n].copy(), "count": self.count[:n].copy(), "clock": self.clock,
                "cfg": self.cfg.__dict__}

    def load_state_dict(self, sd, take_last: bool = True):
        """Load entries (e.g. merged from parallel prefill workers); if more than capacity, keep the most recent."""
        n = len(sd["keys"])
        order = np.argsort(sd["inserted"]) if n else np.arange(0)
        if n > self.cfg.capacity:
            order = order[-self.cfg.capacity:] if take_last else order[: self.cfg.capacity]
        n = len(order)
        self.keys[:n] = sd["keys"][order].to(self.device)
        self.values[:n] = sd["values"][order].to(self.device)
        self.valid[:] = False
        self.valid[:n] = True
        rank = np.arange(1, n + 1)
        self.last_used[:n] = rank
        self.inserted[:n] = rank
        self.count[:n] = sd["count"][order]
        self.size, self.clock = n, n
        self.pending = []


def merge_states(states: list[dict]) -> dict:
    """Merge prefill shards in commit order (each shard's 'inserted' clock is local; interleave by shard rank)."""
    keys, values, ins, cnt = [], [], [], []
    for s in states:
        if len(s["keys"]):
            r = s["inserted"] / max(1, s["inserted"].max())   # normalized commit time within the shard
            keys.append(s["keys"]); values.append(s["values"]); ins.append(r); cnt.append(s["count"])
    if not keys:
        return {"keys": torch.zeros(0), "values": torch.zeros(0), "inserted": np.zeros(0), "count": np.zeros(0)}
    return {"keys": torch.cat(keys), "values": torch.cat(values), "inserted": np.concatenate(ins),
            "count": np.concatenate(cnt)}


# =============================================================================================================
# pi0.5 sampler with ActionCache (same math as PI05Pytorch.sample_actions + euler_integrate)
# =============================================================================================================

@dataclass
class StepTimes:
    emb: float = 0.0       # embed_prefix (vision encoder + language embeddings)
    vlm: float = 0.0       # prefix forward through the VLM (KV cache + output embeddings)
    key: float = 0.0       # key projection
    lookup: float = 0.0    # cache lookup
    head: float = 0.0      # action head: key projection + lookup + denoising (paper's "action head" latency)
    nfe: int = 0
    hit: bool = False
    sim: float = -1.0
    extra: dict = field(default_factory=dict)


class CachedPI05Sampler:
    """Wraps a loaded lerobot PI05Policy. `predict_chunk(batch)` returns the (1, H, 7) normalized-relative action
    chunk exactly as `PI05Policy.predict_action_chunk` would (before the postprocessor), with or without the cache."""

    def __init__(self, policy, cfg: ActionCacheConfig | None, sync_timing: bool = True):
        self.policy, self.model = policy, policy.model
        self.mcfg = self.model.config
        self.N = self.mcfg.num_inference_steps
        self.H = self.mcfg.chunk_size
        self.dev = next(self.model.parameters()).device
        self.cfg = cfg
        self.sync = sync_timing
        self.proj = None
        self.cache = None
        if cfg is not None and cfg.enabled:
            assert 0 <= cfg.n_hit <= self.N
            self.cache = ActionCache(cfg, self.H, self.dev)

    def _t(self):
        if self.sync:
            torch.cuda.synchronize()
        return time.perf_counter()

    @torch.no_grad()
    def _prefix(self, batch, st: StepTimes):
        pol, m = self.policy, self.model
        t0 = self._t()
        images, img_masks = pol._preprocess_images(batch)
        states, state_masks = pol._prepare_memory_states(batch)
        embs, pad, att = m.embed_prefix(images, img_masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK],
                                        states, state_masks)
        t1 = self._t()
        m.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"  # noqa: SLF001
        (h, _), pkv = m.paligemma_with_expert.forward(
            attention_mask=prepare_attention_masks_4d(make_att_2d_masks(pad, att)),
            position_ids=torch.cumsum(pad, dim=1) - 1, past_key_values=None, inputs_embeds=[embs, None], use_cache=True)
        t2 = self._t()
        st.emb, st.vlm = (t1 - t0) * 1e3, (t2 - t1) * 1e3
        return pad, pkv, h

    @torch.no_grad()
    def _euler(self, pad, pkv, x, t_start_step: int, n_steps: int, record_after: int | None = None):
        """x is x_t at t = 1 + t_start_step*dt; run n_steps Euler steps (dt = -1/N), same as euler_integrate.
        Returns (x_final, x after `record_after` total steps from noise, if requested)."""
        dt = -1.0 / self.N
        rec = x if record_after == t_start_step else None
        for j in range(n_steps):
            step = t_start_step + j
            tt = torch.tensor(1.0 + step * dt, dtype=torch.float32, device=self.dev).expand(x.shape[0])
            v = self.model.denoise_step(prefix_pad_masks=pad, past_key_values=pkv, x_t=x, timestep=tt)
            x = x + dt * v
            if record_after is not None and step + 1 == record_after:
                rec = x
        return x, rec

    @torch.no_grad()
    def predict_chunk(self, batch, noise: torch.Tensor | None = None):
        st = StepTimes()
        pad, pkv, h = self._prefix(batch, st)
        shape = (1, self.H, self.mcfg.max_action_dim)
        t0 = self._t()
        if self.cache is None:                                   # base model, N steps from noise
            x0 = noise if noise is not None else self.model.sample_noise(shape, self.dev)
            x, _ = self._euler(pad, pkv, x0, 0, self.N)
            st.nfe = self.N
            st.head = (self._t() - t0) * 1e3
            return x[:, :, : self.policy.config.output_features["action"].shape[0]], st
        cfg = self.cfg
        if self.proj is None:
            self.proj = SparseTernaryProjection(h.numel(), cfg.key_dim, cfg.density, cfg.proj_seed, self.dev)
        k = self.proj(h)
        t1 = self._t()
        i, s = self.cache.lookup(k)
        t2 = self._t()
        st.key, st.lookup, st.sim = (t1 - t0) * 1e3, (t2 - t1) * 1e3, s
        start = self.N - cfg.n_hit                                # steps already "done" by the cached chunk
        if i is not None and s > cfg.t_hit:                       # ---- hit
            st.hit = True
            self.cache.touch(i)
            v = self.cache.values[i]
            if cfg.n_hit == 0:
                x = torch.zeros(shape, device=self.dev)
                x[0, :, : cfg.action_dims] = v
            else:
                t_start = 1.0 + start * (-1.0 / self.N)            # = n_hit / N
                if cfg.pad_fill == "zeros":                         # ASSUMPTION, see module docstring
                    x = torch.zeros(shape, device=self.dev)
                elif cfg.pad_fill == "t_noise":
                    x = t_start * self.model.sample_noise(shape, self.dev)
                elif cfg.pad_fill == "noise":
                    x = self.model.sample_noise(shape, self.dev)
                else:
                    raise ValueError(cfg.pad_fill)
                x[0, :, : cfg.action_dims] = v
                x, _ = self._euler(pad, pkv, x, start, cfg.n_hit)
            st.nfe = cfg.n_hit
        else:                                                     # ---- miss: full generation, keep x_{N-N_hit}
            x0 = noise if noise is not None else self.model.sample_noise(shape, self.dev)
            x, rec = self._euler(pad, pkv, x0, 0, self.N, record_after=start)
            self.cache.add_pending(k, rec[0, :, : cfg.action_dims])
            st.nfe = self.N
        st.head = (self._t() - t0) * 1e3
        return x[:, :, : self.policy.config.output_features["action"].shape[0]], st
