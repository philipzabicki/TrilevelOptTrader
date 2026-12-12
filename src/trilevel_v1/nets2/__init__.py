"""Signal networks of the second network search (branch rl/net-search-v2, user decisions 2026-12-12).

ens      ensemble primitives: every parameter has a leading member axis E (one training seed per member), the
         per-member AdamW and per-member gradient clipping, the per-member initialisation from the member's own seed
blocks   token mixers (attention with RoPE, Mamba-2 SSD, LRU, mLSTM, sLSTM, GRU, ConvNeXt-1D, TSMixer) and the
         channel mixers (SwiGLU / GELU feed-forward), all on (E, B, T, D) tensors
model    genome -> network: stem (per minute or patches), blocks with one or two parallel mixers, read-out, head
"""
