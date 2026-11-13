"""Target engineering of the market-only Student (docs/target_engineering_soft_position_contract.md).

    costs_v1        versioned continuous scoring policy: worst-of-two fee in uncertain tariff windows, funding per
                    minute (settlement minutes NOT excluded), boundary-funding semantics with explicit pending cases
    sources         loader of existing teacher position paths (refit manifest; no f / K / h_min / epsilon read)
    shift_profiles  events of a source path and raw economic profiles of their shifts (Numba kernel, O(N + M*B))
    soft_labels     softmax over the moments of one event, position CDF, 3-column soft targets, cloud collisions
    soft_ce         soft-target cross-entropy adapter (PyTorch, lazy import)
    run             CLI: raw profiles + benchmark; final label export refuses without approved tau / collision policy

The teacher's parameters never enter this layer: the kernel receives prices, costs and a trade list only."""
