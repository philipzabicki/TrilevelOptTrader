"""Target engineering of the market-only Student (docs/target_engineering_soft_position_contract.md, protocol v2).

    costs_v1        versioned continuous scoring policies: v1 (historical; boundary receipts / reversal settlements
                    pending) and v2 (approved adverse order of settlement and fill); worst-of-two fee in uncertain
                    tariff windows; funding per minute (settlement minutes NOT excluded)
    sources         loader of existing teacher position paths (refit manifest; no f / K / h_min / epsilon read)
    shift_profiles  events of a source path and single-event shift profiles (other moments frozen; Numba kernel)
    joint_shift     joint distribution over the ordered shifts of all changes (pair factors, forward-backward
                    marginals) and the minute soft labels FLAT / LONG / SHORT
    soft_labels     tau validation, per-event softmax / CDF labels (single-event view), class mapping
    soft_ce         soft-target cross-entropy adapter (PyTorch, lazy import)
    run             CLI: approved-decision check, joint label export, benchmark, historical v1 profiles
    report          figures of the v1 / v2 reports

tau = 0.001 (common_fixed) is an explicit planning decision of the user (2026-11-13), not tuned and not an optimum;
it is passed explicitly to every kernel. The teacher's parameters never enter this layer."""
