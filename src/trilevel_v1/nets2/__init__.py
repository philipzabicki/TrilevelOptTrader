"""Signal networks of the second network search (branch rl/net-search-v2, user decisions 2026-12-12).

ens      ensemble primitives: every parameter has a leading member axis E (one training seed per member), the
         per-member AdamW and per-member gradient clipping, the per-member initialisation from the member's own seed
blocks   token mixers (attention with RoPE, Mamba-2 SSD, LRU, mLSTM, sLSTM, GRU, ConvNeXt-1D, TSMixer) and the
         channel mixers (SwiGLU / GELU feed-forward), all on (E, B, T, D) tensors
model    genome -> network: stem (per minute or patches), blocks with one or two parallel mixers, read-out, head
"""

# Every network of the package shares a handful of forward functions (EnsembleNet / PolicyNet.forward); each shape,
# grad mode and module instance compiled in a process counts against one per-function recompile limit (8 by default),
# past which torch.compile silently runs the function eagerly - measured: 4-seed PPO update 71 s instead of 40 s after
# one earlier trainer in the same process. A study that compiles many networks in one process calls
# torch._dynamo.reset() between trials (the accumulated limit is 256).
try:
    import torch._dynamo.config as _dcfg
    _dcfg.recompile_limit = max(int(_dcfg.recompile_limit), 64)
except ImportError:
    pass