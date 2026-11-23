"""Hyperliquid BTC-PERP reinforcement-learning environment (rl_env_v1).

Data preparation (Polars) -> Rust engine `hlsim` (Rayon, PyO3) -> TorchRL wrapper -> Python reward
-> replay renderer. Order book source on dev: L2 `l2Book` snapshots + node fills (no L4 exists for dev,
see docs/rl_hyperliquid_env.md). Queue-position fidelity against L4 is NOT validated.
"""
