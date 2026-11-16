# Storage audit - 2026-11-16

Repository ~196.4 GiB logical; D: initially full (0 B). A later external action
freed 45.6 GiB; do not attribute that space to this cleanup.

| Area | GiB |
| --- | ---: |
| Historical extopt, largely model feature inputs | 97.840 |
| Feature experiments | 23.175 |
| Market data | 22.013 |
| Students | 16.649 |
| Oracle targets | 13.703 |
| Active trilevel and its feature stores | 12.045 |

Conservative eligible cleanup: 5867 files, 20.633 GiB. Old solver work buffers:
7.644 GiB; F0/prefix logits: 3.490 GiB; completed metric_comparison diagnostic
feature cache: 9.499 GiB. Keep raw input, exported targets, checkpoints, models,
results, plans and feature files referenced by models. Later authorized reruns
of historical diagnostics may need to regenerate deleted caches.

Initial direct deletion commands were rejected by automatic review (blocked by
policy). No files were removed by those commands. The reviewed cleanup script
adds offline-process checks, coordinator locks, path/symlink checks and unchanged
file metadata verification, and deletes files only from the explicit cache list.
Final execution outcome will be appended below.

Storage changes and benchmarks: docs/PERFORMANCE.md section 44.

## Completed cleanup

The guarded script completed successfully on 2026-11-16: 5867 files removed,
20.633 GiB logical size; actual free-space gain
22,169,767,936 bytes (20.647 GiB, includes filesystem allocation effects).
Before this script: 48,947,179,520 B free; after: 71,116,947,456 B free
(66.233 GiB). The earlier external 45.6 GiB gain is excluded.
Source data, exported targets, models, results and referenced features retained.
Stored active v2 plan matches exactly; no production trials restarted.

## Final validation

60 passed, 1 skipped (Torch not installed in the CPU venv), 45.13 s.
Suite: test_storage, test_feature_generators_soft_v5, test_oracle_external_opt,
test_trilevel_meta, test_atomic_io and test_perf_policy. git diff --check passes.
Before/after selection and saved active plan compatibility checks pass.
No production training, replay or study evaluation was started.
