"""HISTORICAL experiments of the feature-generator stage (not part of the default flow).

lgbm_pilot_*: the 2026-11-08 pilot (commit 537b0b6) in which LightGBM was the baseline and the arbiter of the
selection and the full-period rows 2026-08-01 .. 2026-09-15 were used as validation. The instruction of 2026-11-09
removed that role (LightGBM was never agreed) and the validation range lies inside the registered holdout
(configs/oracle_population.json fold T): this code is kept for provenance of the pilot results only and cannot be
run by the default script; its validation step refuses to read the holdout (data.load_targets).
"""
