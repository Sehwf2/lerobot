"""Merge prefill shards (<dir>/prefill_*_w*of*.cache.pt for one N_hit setting) into one cache file.
usage: python merge_prefill.py <out.pt> <shard.cache.pt> [<shard.cache.pt> ...]
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from actioncache import merge_states  # noqa: E402

out, shards = sys.argv[1], sys.argv[2:]
states = [torch.load(s, weights_only=False) for s in shards]
n_hit = {s["cfg"]["n_hit"] for s in states}
assert len(n_hit) == 1, f"shards from different N_hit settings: {n_hit}"
m = merge_states(states)
m["cfg"] = states[0]["cfg"]
torch.save(m, out)
print(f"merged {len(shards)} shards -> {len(m['keys'])} entries (N_hit={n_hit.pop()}) -> {out}")
